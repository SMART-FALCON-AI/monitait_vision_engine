"""
Score a model (base, or base + LoRA adapter) on the held-out test set and the hand-written questions.

Two tasks, both greedy decoding:

  A. First move   - system prompt + user question only. Did the model call the right tool
                    (or correctly call none)? For SQL: does it pass MVE's own safety check
                    (_ai_sql_problem from routers/ai.py), parse as PostgreSQL, use only real
                    tables/columns, and mention the columns the question needs?
  B. Final answer - the gold conversation up to the last tool result. Does the answer repeat the
                    numbers from the tool result correctly, and is a Persian question answered in Persian?

Usage (inside the mve-qlora container):
  python eval.py --model Qwen/Qwen2.5-1.5B-Instruct --out /out/eval_base.json
  python eval.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter /out/adapter --out /out/eval_ft.json
"""
import argparse
import ast
import json
import os
import re
import time

import sqlglot
import torch
from sqlglot import exp
from transformers import AutoModelForCausalLM, AutoTokenizer

import mve_prompt
from gen_data import new_state

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- MVE's own SQL guard, cut out of ai.py so we test against the production rule
_src = mve_prompt._source()
_ns = {}
for _node in ast.parse(_src).body:
    if isinstance(_node, ast.Assign) and getattr(_node.targets[0], "id", "") in ("_SQL_DENY_WORDS", "_SQL_DENY_FUNCS"):
        _ns[_node.targets[0].id] = ast.literal_eval(_node.value)
exec(mve_prompt._fn_source(_src, "_ai_sql_problem"), _ns)
sql_problem = _ns["_ai_sql_problem"]

# ---- schema, parsed from the query_database tool description (same text the model sees)
_desc = next(t["description"] for t in mve_prompt.get_tools() if t["name"] == "query_database")
SCHEMA = {t: {c.split()[0] for c in cols.split(", ")}
          for t, cols in re.findall(r"(\w+) \(([^)]*)\)", _desc)}

FA_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    t = str(text).translate(FA_TO_ASCII).replace(",", "").replace("٬", "")
    out = set()
    for n in NUM.findall(t):
        try:
            out.add(float(n))
        except ValueError:
            pass
    return out


def is_persian(text):
    # Ignore what is legitimately Latin inside a Persian reply: markdown images/links, URLs and
    # file paths, **bold source names** and the [n] citations of English documents.
    text = re.sub(r"!?\[[^\]]*\]\([^)]*\)|https?://\S+|/[\w./:-]+|\*\*[^*]+\*\*", " ", text)
    text = re.sub(r"\[\d+\]:?.*", " ", text)
    fa = len(re.findall(r"[؀-ۿ]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return fa > 0 and fa >= lat


def parse_tool_calls(text):
    """Qwen2.5 writes tool calls as <tool_call>{json}</tool_call>."""
    calls = []
    for blob in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            d = json.loads(blob)
            args = d.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": d.get("name"), "arguments": args})
        except Exception:
            calls.append({"name": "__unparseable__", "arguments": {}, "raw": blob[:300]})
    return calls


def check_sql(sql, meta):
    r = {"sql_safe": sql_problem(sql) is None, "sql_parses": False, "sql_schema_ok": False, "sql_must": False}
    try:
        tree = sqlglot.parse_one(sql, dialect="postgres")
        r["sql_parses"] = True
    except Exception as e:
        r["sql_error"] = str(e)[:200]
        return r
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    aliases = {a.alias for a in tree.find_all(exp.Alias)} | {"value"}
    for ta in tree.find_all(exp.TableAlias):
        aliases.add(ta.name)
        aliases |= {c.name for c in ta.columns}
    tables = {t.name for t in tree.find_all(exp.Table) if isinstance(t.this, exp.Identifier)}
    bad_tables = sorted(t for t in tables if t not in SCHEMA and t not in ctes)
    cols = set().union(*[SCHEMA[t] for t in tables if t in SCHEMA]) if tables else set()
    bad_cols = sorted({c.name for c in tree.find_all(exp.Column)
                       if c.name and c.name not in cols and c.name not in aliases and c.name not in ctes})
    r["sql_schema_ok"] = not bad_tables and not bad_cols and bool(tables)
    if bad_tables or bad_cols:
        r["sql_unknown"] = bad_tables + bad_cols
    low = sql.lower()
    r["sql_must"] = all(m.lower() in low for m in meta.get("must", [])) and \
        all(t in tables for t in meta.get("tables", []))
    return r


class Runner:
    def __init__(self, model, adapter=None):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def prompt(self, messages, tools):
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=384, batch=6):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            for k, i in enumerate(idx):
                out[i] = self.tok.decode(gen[k, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


def task_a(runner, rows):
    prompts = [runner.prompt(r["messages"][:2], r["tools"]) for r in rows]
    gens = runner.generate(prompts)
    res = []
    for r, g in zip(rows, gens):
        meta = r["meta"]
        calls = parse_tool_calls(g)
        first = calls[0]["name"] if calls else None
        d = {"family": meta.get("family"), "lang": meta.get("lang"), "expected": meta.get("tool"),
             "got": first, "tool_ok": first == meta.get("tool"), "output": g[:600]}
        if meta.get("endpoint") and calls:
            d["endpoint_ok"] = str(calls[0]["arguments"].get("endpoint", "")).split("?")[0] == meta["endpoint"]
            d["tool_ok"] = d["tool_ok"] and d["endpoint_ok"]
        if meta.get("tool") == "query_database":
            sql = calls[0]["arguments"].get("query", "") if calls and first == "query_database" else ""
            d.update(check_sql(sql, meta) if sql else {"sql_safe": False, "sql_parses": False,
                                                       "sql_schema_ok": False, "sql_must": False})
            d["sql"] = sql
        if meta.get("tool") is None and meta.get("lang") == "fa":
            d["lang_ok"] = is_persian(g)
        res.append(d)
    return res


def task_b(runner, rows):
    rows = [r for r in rows if len(r["messages"]) > 2 and r["messages"][-2]["role"] == "tool"]
    prompts = [runner.prompt(r["messages"][:-1], r["tools"]) for r in rows]
    gens = runner.generate(prompts)
    res = []
    for r, g in zip(rows, gens):
        gold = r["messages"][-1]["content"]
        tool_txt = " ".join(m["content"] for m in r["messages"] if m["role"] == "tool")
        facts = numbers(gold) & numbers(tool_txt)
        got = numbers(g)
        d = {"family": r["meta"].get("family"), "lang": r["meta"].get("lang"),
             "facts": sorted(facts), "facts_found": sorted(facts & got),
             "numbers_ok": facts <= got, "tool_call_instead": "<tool_call>" in g, "output": g[:600]}
        if r["meta"].get("lang") == "fa":
            d["lang_ok"] = is_persian(g)
        res.append(d)
    return res


def handwritten_rows():
    st = new_state(__import__("random").Random(7))
    rows = []
    for line in open(os.path.join(HERE, "eval_questions.jsonl"), encoding="utf-8"):
        q = json.loads(line)
        kb = q.get("kb", False)
        rows.append({"messages": [{"role": "system", "content": mve_prompt.system_prompt(st, kb=kb)},
                                  {"role": "user", "content": q["q"]}],
                     "tools": mve_prompt.openai_tools(kb),
                     "meta": {k: v for k, v in q.items() if k not in ("q", "kb")}})
    return rows


def rate(items, key):
    vals = [x[key] for x in items if key in x]
    return {"n": len(vals), "ok": sum(bool(v) for v in vals),
            "rate": round(sum(bool(v) for v in vals) / len(vals), 4) if vals else None}


def summary(a, b, h):
    sqls = [x for x in a if x["expected"] == "query_database"]
    hs = [x for x in h if x["expected"] == "query_database"]
    s = {"test_first_tool": rate(a, "tool_ok"),
         "test_sql_safe": rate(sqls, "sql_safe"), "test_sql_parses": rate(sqls, "sql_parses"),
         "test_sql_schema_ok": rate(sqls, "sql_schema_ok"), "test_sql_has_needed_columns": rate(sqls, "sql_must"),
         "test_final_numbers_ok": rate(b, "numbers_ok"),
         "test_final_persian_ok": rate(b, "lang_ok"),
         "handwritten_first_tool": rate(h, "tool_ok"),
         "handwritten_sql_safe": rate(hs, "sql_safe"), "handwritten_sql_schema_ok": rate(hs, "sql_schema_ok"),
         "by_family_first_tool": {}}
    for fam in sorted({x["family"] for x in a}):
        s["by_family_first_tool"][fam] = rate([x for x in a if x["family"] == fam], "tool_ok")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    test = [json.loads(l) for l in open(os.path.join(HERE, "data", "test.jsonl"), encoding="utf-8")]
    if args.limit:
        test = test[:args.limit]
    t0 = time.time()
    runner = Runner(args.model, args.adapter)
    a = task_a(runner, test)
    b = task_b(runner, test)
    h = task_a(runner, handwritten_rows())
    s = summary(a, b, h)
    s["seconds"] = round(time.time() - t0, 1)
    s["model"], s["adapter"] = args.model, args.adapter
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": s, "task_a": a, "task_b": b, "handwritten": h}, f, ensure_ascii=False, indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()

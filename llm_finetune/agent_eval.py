"""
End-to-end comparison: hand-written loop (production copy) vs LangGraph agent, for each model
served by Ollama. Every run uses the recorded tool results of the test conversation
(ReplayExecutor), so all four combinations see exactly the same "plant".

Per question we record: the tools called, the first SQL, the final answer, wall-clock latency.
Scores (same definitions as eval.py):
  tool_ok          first tool (and endpoint) is the expected one; no tool when none is expected
  sql_*            first query_database call passes MVE's guard, parses, uses real schema
  numbers_ok       every number in the reference answer that came from a tool result appears
  ungrounded       the answer contains a number found in no tool result, question or reference
  persian_ok       Persian question answered in Persian
  approvals        LangGraph only: propose_config_change paused for approval (auto-approved here)

Usage (inside the mve-qlora container, Ollama reachable at --base):
  python agent_eval.py --base http://mve-qlora-ollama:11434/v1 --models mve-base mve-assistant --out /out/agents.json
"""
import argparse
import json
import math
import os
import statistics
import time

from eval import check_sql, is_persian, numbers
from hand_loop import run as hand_run
from langgraph_agent import Assistant, ReplayExecutor, make_llm

HERE = os.path.dirname(os.path.abspath(__file__))


def classify_numbers(extra, tool_nums):
    """Split numbers that are not literally in the tool output / question / reference answer into
    derived (a+b, a-b, a/b, a/(a+b) or a/total as a percentage, correctly rounded to 2 decimals),
    slip (within 0.5 of such a value: wrong arithmetic or rounding) and invented (nothing close)."""
    vals = sorted(tool_nums)[:80]
    total = sum(vals)
    cands = {100 * a / total for a in vals} if total else set()      # share of the total (class shares)
    for a in vals:
        for b in vals:
            cands.update((a + b, abs(a - b)))
            if b:
                cands.add(100 * a / b)
            if a + b:
                cands.add(100 * a / (a + b))
    out = {"derived": [], "slip": [], "invented": []}
    for n in extra:
        best = min((abs(n - c) for c in cands), default=1e9)
        out["derived" if best <= 0.005 + 1e-9 else "slip" if best <= 0.5 else "invented"].append(n)
    return out


def grade(row, calls, answer):
    meta = row["meta"]
    first = calls[0] if calls else None
    d = {"family": meta.get("family"), "lang": meta.get("lang"), "expected": meta.get("tool"),
         "calls": [c["name"] for c in calls], "answer": (answer or "")[:800]}
    d["tool_ok"] = (first["name"] if first else None) == meta.get("tool")
    if meta.get("endpoint") and first:
        d["tool_ok"] = d["tool_ok"] and str(first["args"].get("endpoint", "")).split("?")[0] == meta["endpoint"]
    if meta.get("tool") == "query_database":
        sql = next((c["args"].get("query", "") for c in calls if c["name"] == "query_database"), "")
        d.update(check_sql(sql, meta) if sql else {"sql_safe": False, "sql_parses": False,
                                                   "sql_schema_ok": False, "sql_must": False})
        d["sql"] = sql
    tool_txt = " ".join(m["content"] for m in row["messages"] if m["role"] == "tool")
    gold = row["messages"][-1]["content"]
    if tool_txt:
        facts = numbers(gold) & numbers(tool_txt)
        got = numbers(answer or "")
        d["numbers_ok"] = facts <= got
        allowed = numbers(tool_txt) | numbers(gold) | numbers(row["messages"][1]["content"]) | set(range(0, 11))
        d["ungrounded"] = sorted(n for n in got if n not in allowed)
        d.update({f"numbers_{k}": v for k, v in classify_numbers(d["ungrounded"], numbers(tool_txt)).items()})
    if meta.get("lang") == "fa":
        d["persian_ok"] = is_persian(answer or "")
    return d


def run_hand(base, model, row):
    ex = ReplayExecutor(row)
    kb = any(t["function"]["name"] == "search_knowledge" for t in row["tools"])
    t0 = time.time()
    try:
        ans = hand_run(base, model, row["messages"][0]["content"], row["messages"][1]["content"], ex, kb=kb)
        err = None
    except Exception as e:
        ans, err = "", repr(e)[:300]
    return ex.calls, ans, time.time() - t0, err, 0


def run_graph(base, model, row, i):
    ex = ReplayExecutor(row)
    kb = any(t["function"]["name"] == "search_knowledge" for t in row["tools"])
    bot = Assistant(make_llm(base, model), ex, kb=kb)
    bot.system = row["messages"][0]["content"]          # the exact prompt the test row was made with
    t0, approvals = time.time(), 0
    try:
        r = bot.ask(f"t{i}", row["messages"][1]["content"])
        while r["status"] == "needs_approval":
            approvals += 1
            r = bot.approve(f"t{i}", True)
        ans, err = r["answer"], None
    except Exception as e:
        ans, err = "", repr(e)[:300]
    return ex.calls, ans, time.time() - t0, err, approvals


def rate(items, key):
    v = [x[key] for x in items if key in x]
    return {"n": len(v), "ok": sum(bool(x) for x in v), "rate": round(sum(bool(x) for x in v) / len(v), 4) if v else None}


def summarize(res):
    sql = [x for x in res if x["expected"] == "query_database"]
    lat = sorted(x["latency_s"] for x in res)
    return {"tool_ok": rate(res, "tool_ok"), "sql_safe": rate(sql, "sql_safe"), "sql_parses": rate(sql, "sql_parses"),
            "sql_schema_ok": rate(sql, "sql_schema_ok"), "sql_has_needed_columns": rate(sql, "sql_must"),
            "numbers_ok": rate(res, "numbers_ok"),
            "answers_with_ungrounded_numbers": sum(1 for x in res if x.get("ungrounded")),
            "answers_with_derived_numbers": sum(1 for x in res if x.get("numbers_derived")),
            "answers_with_arithmetic_slips": sum(1 for x in res if x.get("numbers_slip")),
            "answers_with_invented_numbers": sum(1 for x in res if x.get("numbers_invented")),
            "persian_ok": rate(res, "persian_ok"),
            "errors": sum(1 for x in res if x["error"]), "approvals": sum(x["approvals"] for x in res),
            "latency_mean_s": round(statistics.mean(lat), 2), "latency_median_s": round(statistics.median(lat), 2),
            "latency_p95_s": round(lat[max(0, math.ceil(0.95 * len(lat)) - 1)], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--loops", nargs="+", default=["hand", "langgraph"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(HERE, "data", "test.jsonl"), encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]

    report = {"summary": {}, "detail": {}}
    for model in args.models:
        # untimed warm-up: the first request loads the weights into the GPU (about 2 minutes cold)
        run_hand(args.base, model, rows[0])
        for loop in args.loops:
            key = f"{loop}/{model}"
            res = []
            for i, row in enumerate(rows):
                calls, ans, sec, err, appr = (run_hand(args.base, model, row) if loop == "hand"
                                              else run_graph(args.base, model, row, i))
                d = grade(row, calls, ans)
                d.update(latency_s=round(sec, 2), error=err, approvals=appr)
                res.append(d)
            report["summary"][key] = summarize(res)
            report["detail"][key] = res
            print(key, json.dumps(report["summary"][key]), flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

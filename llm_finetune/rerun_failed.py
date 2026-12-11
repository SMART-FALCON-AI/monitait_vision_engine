"""
Re-run, once, only the questions in agents.json that failed for infrastructure reasons
(connection error / timeout from the Ollama server), then recompute the summaries.

Why this exists: during the first comparison run Ollama's model process was killed by the OS
under memory pressure (the laptop disk was nearly full), and every request in the next few minutes
failed with "Connection error" after ~21 s. Those failures say nothing about the model or the loop,
so they are re-asked on an idle server. Re-run rows are marked rerun=true in the detail.

  python rerun_failed.py --base http://mve-qlora-ollama:11434/v1 --file /out/agents.json
"""
import argparse
import json
import os

from agent_eval import grade, run_graph, run_hand, summarize

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--file", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(HERE, "data", "test.jsonl"), encoding="utf-8")]
    d = json.load(open(args.file, encoding="utf-8"))
    redo = []
    for key, items in d["detail"].items():
        loop, model = key.split("/", 1)
        todo = [i for i, x in enumerate(items) if x.get("error")]
        if not todo:
            continue
        run_hand(args.base, model, rows[0])          # untimed warm-up
        for i in todo:
            calls, ans, sec, err, appr = (run_hand(args.base, model, rows[i]) if loop == "hand"
                                          else run_graph(args.base, model, rows[i], i))
            g = grade(rows[i], calls, ans)
            g.update(latency_s=round(sec, 2), error=err, approvals=appr, rerun=True,
                     first_error=items[i]["error"])
            items[i] = g
            redo.append((key, i, err))
        d["summary"][key] = summarize(items)
    d["notes"] = ("Questions that first failed with infrastructure errors (Ollama runner killed under memory "
                  "pressure: connection errors and one timeout) were re-run once on an idle server; "
                  "they are marked rerun=true with the original error in first_error.")
    json.dump(d, open(args.file, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("rerun:", redo)
    for k, s in d["summary"].items():
        print(k, json.dumps(s))


if __name__ == "__main__":
    main()

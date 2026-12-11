"""
Charts + a compact results file for the report, built only from measured result files.

  python make_report_assets.py /out report     (inside the mve-qlora container)

Reads  /out/eval_base.json, /out/eval_ft.json, /out/agents.json, /out/adapter/train_log.json
Writes report/results_summary.json and report/*.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
load = lambda n: json.load(open(os.path.join(src, n), encoding="utf-8"))
base, ft, agents = load("eval_base.json")["summary"], load("eval_ft.json")["summary"], load("agents.json")["summary"]
tlog = load("adapter/train_log.json")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#9aa0a6"


def bars(fname, title, labels, series, ylabel="% of questions", width=7.2):
    fig, ax = plt.subplots(figsize=(width, 3.6), dpi=160)
    w = 0.8 / len(series)
    for k, (name, vals, color) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * w for i in range(len(labels))]
        b = ax.bar(xs, vals, w, label=name, color=color)
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(series))
    fig.tight_layout()
    fig.savefig(os.path.join(dst, fname))
    plt.close(fig)


pc = lambda d: 100 * d["rate"] if d and d.get("rate") is not None else 0
keys = [("test_first_tool", "First tool\n(150)"), ("test_sql_safe", "SQL safe\n(82)"),
        ("test_sql_schema_ok", "SQL real schema\n(82)"), ("test_final_numbers_ok", "Numbers copied\n(145)"),
        ("test_final_persian_ok", "Persian reply\n(75)"), ("handwritten_first_tool", "Hand-written\nfirst tool (40)")]
bars("part1_base_vs_ft.png", "Part 1: base vs fine-tuned Qwen2.5-1.5B (same held-out questions)",
     [l for _, l in keys], [("Base", [pc(base[k]) for k, _ in keys], GREY),
                            ("Fine-tuned (QLoRA)", [pc(ft[k]) for k, _ in keys], BLUE)])

fams = sorted(base["by_family_first_tool"])
bars("part1_by_family.png", "Right first tool by question type",
     [f.removeprefix("s_").replace("_", "\n") for f in fams],
     [("Base", [pc(base["by_family_first_tool"][f]) for f in fams], GREY),
      ("Fine-tuned", [pc(ft["by_family_first_tool"][f]) for f in fams], BLUE)], width=9.5)

hist = [h for h in tlog["history"] if "loss" in h]
fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=160)
ax.plot([h["step"] for h in hist], [h["loss"] for h in hist], color=BLUE, marker="o", ms=3)
ev = [h for h in tlog["history"] if "eval_loss" in h]
if ev:
    ax.scatter([h["step"] for h in ev], [h["eval_loss"] for h in ev], color=ORANGE, zorder=3, label="validation loss")
    ax.legend(frameon=False, fontsize=8)
ax.set_xlabel("optimizer step (16 conversations each)")
ax.set_ylabel("training loss")
ax.set_title("QLoRA training loss, 1 epoch", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(dst, "train_loss.png"))
plt.close(fig)

combos = list(agents)
akeys = [("tool_ok", "First tool"), ("sql_schema_ok", "SQL real schema"), ("numbers_ok", "Numbers copied"),
         ("persian_ok", "Persian reply")]
palette = [GREY, "#c4c8cc", BLUE, "#8fb5f0"]
bars("part2_loops.png", "Part 2: hand-written loop vs LangGraph, served by Ollama (Q8_0)",
     [l for _, l in akeys], [(c, [pc(agents[c][k]) for k, _ in akeys], palette[i % 4]) for i, c in enumerate(combos)])

fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=160)
ax.barh(combos, [agents[c]["latency_median_s"] for c in combos], color=palette[:len(combos)])
for i, c in enumerate(combos):
    ax.text(agents[c]["latency_median_s"], i, f"  median {agents[c]['latency_median_s']} s, p95 {agents[c]['latency_p95_s']} s",
            va="center", fontsize=7)
ax.set_xlabel("seconds per question (end to end, warm model)")
ax.set_title("Latency", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(dst, "part2_latency.png"))
plt.close(fig)

json.dump({"part1": {"base": base, "fine_tuned": ft},
           "training": {"stats": tlog["stats"], "args": tlog["args"], "metrics": tlog["train"],
                        "eval_loss": [h["eval_loss"] for h in ev]},
           "part2": agents}, open(os.path.join(dst, "results_summary.json"), "w"), indent=1)
print("ok", sorted(os.listdir(dst)))

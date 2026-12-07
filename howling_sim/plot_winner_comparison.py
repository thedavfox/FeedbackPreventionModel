"""Single-loop winner vs multi-input winner, side by side. Just the two
clear winners -- not every finalist -- per instructions. Kept as a script
so it can be re-run if either winner changes later.

Winners (as agreed in conversation):
  single-loop:  best-accuracy 175/25/200 (clearly dominates the two
                late-bias picks on legit% and howl rate)
  multi-input:  150/25/175 tau=0.001 (dominates 175/25/200 on both
                legit% and before-ramp%, roughly tied on howl rate)

Only legit%/before-ramp%/too-late%/howl-rate are compared -- NOT reward.
The two pipelines' reward formulas are not on the same scale (single-loop:
margin-state-based; multi-input: its own), so a raw reward comparison
across domains would be misleading. The timing breakdown and howl rate ARE
directly comparable: both reuse the same STATE_NAMES/thresholds_db and the
same before-ramp/legit/too-late definitions.

Usage:
    ../.venv/bin/python plot_winner_comparison.py --results-dir ../results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SINGLE_LOOP_WINNER = ("best-accuracy", 175, 25)
MULTI_INPUT_WINNER = "150/25/175"
WINNER_COLOR = {"Single-loop\n175/25/200": "tab:blue", "Multi-input\n150/25/175": "tab:green"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("../results"))
    args = ap.parse_args()

    with open(args.results_dir / "late_vs_accuracy_comparison_weighted.csv", newline="") as f:
        single_rows = {(r["label"], int(float(r["frame_ms"])), int(float(r["gap_ms"]))): r
                       for r in csv.DictReader(f)}
    with open(args.results_dir / "late_vs_accuracy_comparison.csv", newline="") as f:
        single_full = {(r["label"], int(float(r["frame_ms"])), int(float(r["gap_ms"]))): r
                       for r in csv.DictReader(f)}
    with open(args.results_dir / "stems_finalists_comparison.csv", newline="") as f:
        multi_rows = {r["label"]: r for r in csv.DictReader(f)}

    single = single_rows[SINGLE_LOOP_WINNER]
    single_f = single_full[SINGLE_LOOP_WINNER]
    multi = multi_rows[MULTI_INPUT_WINNER]

    names = ["Single-loop\n175/25/200", "Multi-input\n150/25/175"]
    colors = [WINNER_COLOR[n] for n in names]

    # --- figure 1: timing breakdown, side by side
    fig, ax = plt.subplots(figsize=(7, 5))
    cats = ["before_ramp", "legit", "too_late"]
    cat_labels = ["Before ramp\n(false alarm)", "Legit\n(correct window)", "Too late"]
    cat_colors = ["tab:red", "tab:green", "tab:gray"]
    x = range(len(cats))
    width = 0.35
    single_vals = [float(single[f"weighted_pct_{c}"]) for c in cats]
    multi_vals = [float(multi[f"weighted_pct_{c}"]) for c in cats]
    bars_s = ax.bar([xi - width / 2 for xi in x], single_vals, width=width, label=names[0],
                   color=colors[0])
    bars_m = ax.bar([xi + width / 2 for xi in x], multi_vals, width=width, label=names[1],
                   color=colors[1])
    for bars, vals in ((bars_s, single_vals), (bars_m, multi_vals)):
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), ha="center",
                       va="bottom", fontsize=9, textcoords="offset points", xytext=(0, 2))
    ax.set_xticks(list(x))
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylabel("% of test clips (weighted)")
    ax.set_ylim(0, 100)
    ax.set_title("Clear winners: when did the first action land?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_winner_comparison_timing.png", dpi=150)
    plt.close(fig)

    # --- figure 2: howl rate, side by side (the one outcome metric that's
    # directly comparable across the two pipelines -- see module docstring)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    howl = [100 * float(single_f["howl_rate"]), 100 * float(multi["howl_rate"])]
    bars = ax.bar(names, howl, color=colors)
    for b, v in zip(bars, howl):
        ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                   fontsize=10, textcoords="offset points", xytext=(0, 3))
    ax.set_ylabel("Howl rate (%)")
    ax.set_title("Clear winners: howl rate")
    ax.set_ylim(0, max(howl) * 1.2)
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_winner_comparison_howl_rate.png", dpi=150)
    plt.close(fig)

    print("saved fig_winner_comparison_timing.png, fig_winner_comparison_howl_rate.png")
    print(f"NOTE: reward intentionally not compared -- the two pipelines' reward "
         f"formulas are not on the same scale (see module docstring)")


if __name__ == "__main__":
    main()

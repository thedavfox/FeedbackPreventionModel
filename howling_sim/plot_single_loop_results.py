"""Figures for the three single-loop finalists (results/late_vs_accuracy_
comparison.csv / _weighted.csv). Kept as a script, not a one-off notebook,
so it can be re-run if the baselines/finalists change later.

Usage:
    ../.venv/bin/python plot_single_loop_results.py --results-dir ../results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# same policy-color convention used elsewhere in this repo (rescore_shaped_reward.py)
MODEL_COLOR = {"late-bias 100/25/125": "tab:orange", "late-bias 100/50/150": "tab:red",
              "best-accuracy 175/25/200": "tab:blue"}
LABELS = {
    ("late-bias", 100, 25): "late-bias 100/25/125",
    ("late-bias", 100, 50): "late-bias 100/50/150",
    ("best-accuracy", 175, 25): "best-accuracy 175/25/200",
}


def load_rows(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        key = (r["label"], int(float(r["frame_ms"])), int(float(r["gap_ms"])))
        out[LABELS.get(key, f"{r['label']} {r['frame_ms']}/{r['gap_ms']}")] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("../results"))
    args = ap.parse_args()
    weighted = load_rows(args.results_dir / "late_vs_accuracy_comparison_weighted.csv")
    full = load_rows(args.results_dir / "late_vs_accuracy_comparison.csv")
    names = list(weighted.keys())
    colors = [MODEL_COLOR[n] for n in names]

    # --- figure 1: before-ramp / legit / too-late breakdown (per-track weighted)
    fig, ax = plt.subplots(figsize=(8, 5))
    cats = ["before_ramp", "legit", "too_late"]
    cat_labels = ["Before ramp\n(false alarm)", "Legit\n(correct window)", "Too late"]
    x = range(len(names))
    width = 0.25
    cat_colors = ["tab:red", "tab:green", "tab:gray"]
    for i, (cat, clabel, ccolor) in enumerate(zip(cats, cat_labels, cat_colors)):
        vals = [float(weighted[n][f"weighted_pct_{cat}"]) for n in names]
        offs = [xi + (i - 1) * width for xi in x]
        bars = ax.bar(offs, vals, width=width, label=clabel, color=ccolor)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v),
                       ha="center", va="bottom", fontsize=8, textcoords="offset points",
                       xytext=(0, 2))
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=10, ha="right", fontsize=9)
    ax.set_ylabel("% of test clips (per-track weighted)")
    ax.set_title("Single-loop finalists: when did the first action land?")
    ax.legend(frameon=False)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_single_loop_timing_breakdown.png", dpi=150)
    plt.close(fig)

    # --- figure 2: howl rate and reward, side by side
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    howl = [100 * float(full[n]["howl_rate"]) for n in names]
    reward = [float(full[n]["reward"]) for n in names]
    for ax, vals, title, fmt in zip(axes, (howl, reward),
                                    ("Howl rate (%)", "Reward (margin-based)"),
                                    ("{:.1f}%", "{:.1f}")):
        bars = ax.bar(names, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                       ha="center", va="bottom" if v >= 0 else "top", fontsize=9,
                       textcoords="offset points", xytext=(0, 2 if v >= 0 else -2))
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
    fig.suptitle("Single-loop finalists: outcome")
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_single_loop_howl_reward.png", dpi=150)
    plt.close(fig)

    # --- figure 3: lateness distribution (mean/median/max), for the too-late cases
    fig, ax = plt.subplots(figsize=(7, 4.5))
    means = [float(full[n]["lateness_mean_s"]) for n in names]
    medians = [float(full[n]["lateness_median_s"]) for n in names]
    maxes = [float(full[n]["lateness_max_s"]) for n in names]
    width = 0.25
    x = range(len(names))
    for i, (vals, lbl, c) in enumerate(zip((means, medians, maxes),
                                           ("Mean", "Median", "Max"),
                                           ("tab:blue", "tab:cyan", "tab:gray"))):
        offs = [xi + (i - 1) * width for xi in x]
        bars = ax.bar(offs, vals, width=width, label=lbl, color=c)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}s", (b.get_x() + b.get_width() / 2, v), ha="center",
                       va="bottom", fontsize=8, textcoords="offset points", xytext=(0, 2))
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=10, ha="right", fontsize=9)
    ax.set_ylabel("Seconds late (when too late)")
    ax.set_title("Single-loop finalists: how late, when late?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_single_loop_lateness.png", dpi=150)
    plt.close(fig)

    print("saved fig_single_loop_timing_breakdown.png, fig_single_loop_howl_reward.png, "
         "fig_single_loop_lateness.png")


if __name__ == "__main__":
    main()

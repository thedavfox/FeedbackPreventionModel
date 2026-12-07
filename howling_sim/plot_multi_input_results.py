"""Figures for the multi-input (stems) finalists (results/stems_finalists_
comparison.csv, with the rule/never_cut baselines pulled from results/
stems_window_sweep.csv for the same two configs). Kept as a script so it
can be re-run if the baselines/finalists change later.

Usage:
    ../.venv/bin/python plot_multi_input_results.py --results-dir ../results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICY_COLOR = {"pomdp": "tab:blue", "rule": "tab:purple", "never_cut": "tab:gray"}
FINALISTS = ["150/25/175", "175/25/200"]


def load_finalists(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def load_sweep(path: Path) -> dict[tuple, dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {(int(float(r["window_ms"])), int(float(r["gap_ms"]))): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("../results"))
    args = ap.parse_args()
    finalists = load_finalists(args.results_dir / "stems_finalists_comparison.csv")
    sweep = load_sweep(args.results_dir / "stems_window_sweep.csv")

    def sweep_row(label):
        w, g, _ = label.split("/")
        return sweep[(int(w), int(g))]

    # --- figure 1: before-ramp / legit / too-late, pomdp vs rule, per config
    fig, axes = plt.subplots(1, len(FINALISTS), figsize=(11, 5), sharey=True)
    cats = ["before_ramp", "legit", "too_late"]
    cat_labels = ["Before ramp", "Legit", "Too late"]
    cat_colors = ["tab:red", "tab:green", "tab:gray"]
    for ax, label in zip(axes, FINALISTS):
        fr = finalists[label]
        sr = sweep_row(label)
        pomdp_vals = [float(fr[f"weighted_pct_{c}"]) for c in cats]
        rule_vals = [float(sr[f"rule_{c}"]) for c in cats]
        x = range(len(cats))
        width = 0.35
        bars_p = ax.bar([xi - width / 2 for xi in x], pomdp_vals, width=width, label="pomdp",
                       color=POLICY_COLOR["pomdp"])
        bars_r = ax.bar([xi + width / 2 for xi in x], rule_vals, width=width, label="rule",
                       color=POLICY_COLOR["rule"])
        for bars, vals in ((bars_p, pomdp_vals), (bars_r, rule_vals)):
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), ha="center",
                           va="bottom", fontsize=8, textcoords="offset points", xytext=(0, 2))
        ax.set_xticks(list(x))
        ax.set_xticklabels(cat_labels, fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% of test clips (per-beat weighted)")
    axes[0].legend(frameon=False, loc="upper center")
    fig.suptitle("Multi-input finalists vs the multi-mic rule: when did the first action land?")
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_multi_input_timing_breakdown.png", dpi=150)
    plt.close(fig)

    # --- figure 2: howl rate and reward, pomdp vs rule vs never_cut, per config
    fig, axes = plt.subplots(2, len(FINALISTS), figsize=(11, 8))
    for col, label in enumerate(FINALISTS):
        fr = finalists[label]
        sr = sweep_row(label)
        names = ["pomdp", "rule", "never_cut"]
        howl = [100 * float(fr["howl_rate"]), 100 * float(sr["rule_howl"]),
               100 * float(sr["never_cut_howl"])]
        reward = [float(fr["reward"]), float(sr["rule_reward"]), float(sr["never_cut_reward"])]
        colors = [POLICY_COLOR[n] for n in names]
        for row, vals, title, fmt in zip((0, 1), (howl, reward),
                                         (f"{label}: howl rate (%)", f"{label}: reward"),
                                         ("{:.1f}%", "{:.1f}")):
            ax = axes[row][col]
            bars = ax.bar(names, vals, color=colors)
            for b, v in zip(bars, vals):
                ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), ha="center",
                           va="bottom" if v >= 0 else "top", fontsize=9,
                           textcoords="offset points", xytext=(0, 2 if v >= 0 else -2))
            ax.set_title(title, fontsize=10)
            ax.axhline(0, color="black", linewidth=0.5)
    fig.suptitle("Multi-input finalists: outcome vs baselines")
    fig.tight_layout()
    fig.savefig(args.results_dir / "fig_multi_input_howl_reward.png", dpi=150)
    plt.close(fig)

    print("saved fig_multi_input_timing_breakdown.png, fig_multi_input_howl_reward.png")


if __name__ == "__main__":
    main()

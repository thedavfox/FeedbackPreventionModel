"""Run the single-instrument QMDP policy on the held-out test clips and
produce the two headline figures + a numeric score table.

Figure 1 (per-clip trajectory): for one example test clip, true margin
(what would have happened with no intervention) vs. the realised margin
(what actually happened with the policy's cuts), the belief that the
channel is currently howling, cut actions as tick marks, and the true
onset time -- this is the plot that shows WHETHER and HOW EARLY the agent
caught the howl.

Figure 2 (held-out summary): per-file howling rate, lead time and gain lost
across all held-out source files -- this is the plot that shows overall
policy quality and the safety/conservatism tradeoff.

Also prints (and saves to CSV) the same per-file + aggregate numbers as
evaluate_single_instrument.py.

Usage:
    ../.venv/bin/python visualize_single_instrument.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --transition transition_matrix_single.npz \
        --observation observation_model_single.npz \
        --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB, STATE_NAMES  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_live as live  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402


def plot_clip_trajectory(result: dict, clip_name: str, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(result["times"], result["true_margin_db"], "--", color="tab:gray",
             label="true margin (no intervention)")
    ax1.plot(result["times"], result["realised_margin_db"], "-", color="tab:blue",
             label="realised margin (with policy)")
    ax1.axhline(0.0, color="red", linewidth=0.8, label="howling threshold")
    if result["true_onset"] is not None:
        ax1.axvline(result["true_onset"], color="red", linestyle=":", alpha=0.6,
                   label="true onset (no intervention)")
    cut_times = result["times"][result["actions"] == pomdp.CUT]
    if len(cut_times):
        ax1.scatter(cut_times, np.zeros_like(cut_times) - 2, marker="|", color="black",
                   s=80, label="cut action")
    ax1.set_ylabel("margin to instability (dB)\nhigher = safer")
    ax1.set_title(f"{clip_name}: margin & belief trajectory "
                 f"({'HOWLED' if result['howled'] else 'caught'})")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(result["times"], result["belief_howling"], color="tab:red")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("belief P(howling)")
    ax2.set_xlabel("time (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary(per_file: dict, out_path: Path):
    files = sorted(per_file)
    howl_rate = [np.mean([r["howled"] for r in per_file[f]]) for f in files]
    lead = [np.mean([r["lead_time"] for r in per_file[f] if r["lead_time"] is not None] or [np.nan])
            for f in files]
    gain_lost = [np.mean([r["gain_lost_db"] for r in per_file[f]]) for f in files]
    labels = [f"instr_{f:03d}" for f in files]

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, values, title, color in zip(
            axes, [howl_rate, lead, gain_lost],
            ["howling rate (fraction of clips that still howled)",
             "mean lead time (s, + = caught before onset)",
             "mean gain lost (dB, cumulative cuts)"],
            ["tab:red", "tab:green", "tab:blue"]):
        ax.bar(labels, values, color=color)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.5)
    axes[-1].tick_params(axis="x", rotation=45)
    fig.suptitle("Held-out test files: policy performance summary")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--transition", type=Path, required=True)
    ap.add_argument("--observation", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--example-clip", default=None,
                    help="clip name to use for Figure 1 (default: first test clip that howled, "
                         "else the first test clip)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trans = np.load(args.transition)
    obs_model = np.load(args.observation)
    P = pomdp.build_transition_models(trans["P"])
    Q = pomdp.value_iteration(P)
    means, stds = obs_model["means"], obs_model["stds"]

    rows = gt.load_qc_report(args.hsi_root)
    sources = gt.load_sources_full(args.hsi_root)

    per_file = defaultdict(list)
    results_by_clip = {}
    for row in rows:
        s_idx = gt.source_index(row["clip"])
        src = sources[f"instr_{s_idx:03d}.wav"]
        if row["status"] != "ok" or src["split"] != "test":
            continue
        result = live.simulate_closed_loop(row, args.hsi_root, src["original_file"],
                                           Q, means, stds, P, tuple(args.thresholds_db))
        per_file[s_idx].append(result)
        results_by_clip[row["clip"]] = result

    if not results_by_clip:
        raise SystemExit(f"no test 'ok' clips found under {args.hsi_root}")

    # ---------------------------------------------------------------- scores
    rows_out = []
    howl_rates, leads, gains_lost = [], [], []
    print(f"{len(per_file)} held-out source files, {len(results_by_clip)} clips\n")
    for s_idx, results in sorted(per_file.items()):
        howl_rate = float(np.mean([r["howled"] for r in results]))
        leads_f = [r["lead_time"] for r in results if r["lead_time"] is not None]
        gain_f = float(np.mean([r["gain_lost_db"] for r in results]))
        howl_rates.append(howl_rate)
        gains_lost.append(gain_f)
        mean_lead = float(np.mean(leads_f)) if leads_f else float("nan")
        if leads_f:
            leads.append(mean_lead)
        print(f"instr_{s_idx:03d}  n={len(results):3d}  howl_rate={howl_rate:.2f}  "
              f"mean_lead_s={mean_lead:6.2f}  gain_lost_db={gain_f:6.1f}")
        rows_out.append({"source": f"instr_{s_idx:03d}", "n_clips": len(results),
                         "howl_rate": howl_rate, "mean_lead_s": mean_lead,
                         "mean_gain_lost_db": gain_f})

    print(f"\n=== across {len(per_file)} held-out files (mean +/- std of per-file means) ===")
    print(f"howling rate:  {np.mean(howl_rates):.3f} +/- {np.std(howl_rates):.3f}")
    if leads:
        print(f"lead time (s): {np.mean(leads):.2f} +/- {np.std(leads):.2f}")
    print(f"gain lost (dB): {np.mean(gains_lost):.1f} +/- {np.std(gains_lost):.1f}")

    scores_csv = args.out_dir / "scores_single_instrument.csv"
    with open(scores_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nscores saved to {scores_csv}")

    # ---------------------------------------------------------------- plots
    example = args.example_clip
    if example is None:
        howled_clips = [c for c, r in results_by_clip.items() if r["howled"]]
        example = howled_clips[0] if howled_clips else next(iter(results_by_clip))
    fig1_path = args.out_dir / "fig1_clip_trajectory.png"
    plot_clip_trajectory(results_by_clip[example], example, fig1_path)
    print(f"Figure 1 (clip trajectory, {example}) saved to {fig1_path}")

    fig2_path = args.out_dir / "fig2_held_out_summary.png"
    plot_summary(per_file, fig2_path)
    print(f"Figure 2 (held-out summary) saved to {fig2_path}")


if __name__ == "__main__":
    main()

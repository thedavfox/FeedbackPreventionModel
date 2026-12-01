"""Run the audio-only evaluation (evaluate_single_instrument.py) and produce
the headline figures and score tables.

Figure 1 (clip trajectory): for one held-out clip, the margin with and
  without the POMDP's cuts, cut times, and the belief that it is howling.
Figure 2 (policy comparison): howl rate, lead time, false cuts, gain lost and
  reward for the POMDP, the rule detector and never-cut (mean +/- std across
  held-out source files).
Figure 3 (tuning trade-off): howl rate vs false cuts per clip on the training
  tuning subset as tau (POMDP) and q (rule) sweep; chosen settings ringed.
Figure 4 (features by state): how each audio feature is distributed in each
  hidden state on training clips; shows which states audio can tell apart.

Saves results/scores_single_instrument.csv (per file, POMDP),
results/baselines_single_instrument.csv (one row per policy) and
results/tuning_single_instrument.csv (every tuning candidate).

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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB, STATE_NAMES  # noqa: E402
import evaluate_single_instrument as ev_mod  # noqa: E402
import hsi_features as feat  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402

POLICY_COLORS = {"pomdp": "tab:blue", "rule": "tab:purple", "never_cut": "tab:gray"}
STATE_COLORS = ["tab:green", "tab:olive", "tab:orange", "tab:red"]


def plot_clip_trajectory(result: dict, clip_name: str, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(result["times"], result["true_margin_db"], "--", color="tab:gray",
             label="margin, no intervention")
    ax1.plot(result["times"], result["realised_margin_db"], "-", color="tab:blue",
             label="margin with POMDP cuts")
    ax1.axhline(0.0, color="red", linewidth=0.8, label="howling threshold")
    if result["true_onset"] is not None:
        ax1.axvline(result["true_onset"], color="red", linestyle=":", alpha=0.6,
                    label="onset without intervention")
    cut_times = result["times"][result["actions"] == pomdp.CUT]
    if len(cut_times):
        lo = min(result["true_margin_db"].min(), result["realised_margin_db"].min()) - 0.5
        ax1.scatter(cut_times, np.full_like(cut_times, lo), marker="|", color="black",
                    s=120, label="cut")
    ax1.set_ylabel("margin to instability (dB)\nhigher = safer")
    ax1.set_title(f"{clip_name}: margin and belief ({'howled' if result['howled'] else 'caught'})")
    ax1.legend(loc="upper right", fontsize=8)
    ax2.plot(result["times"], result["belief_howling"], color="tab:red")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("belief P(howling)")
    ax2.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_policy_comparison(table: list[dict], out_path: Path):
    names = [r["policy"] for r in table]
    colors = [POLICY_COLORS.get(n, "black") for n in names]
    panels = [("howled", "howl rate (fraction of clips that still howled)"),
              ("lead_time", "lead time (s before natural onset; clips with a cut)"),
              ("false_cuts", "false cuts per clip (cut while stable)"),
              ("gain_lost_db", "gain lost by clip end (dB)"),
              ("reward", "reward per clip (higher is better)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 11), sharex=True)
    for ax, (m, title) in zip(axes, panels):
        vals = [r[f"{m}_mean"] for r in table]
        ax.bar(names, vals, yerr=[r[f"{m}_std"] for r in table], color=colors, capsize=4)
        for x, v in enumerate(vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}", (x, v),
                            textcoords="offset points", xytext=(14, 3), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.5)
        if m == "reward":
            ax.set_yscale("symlog", linthresh=10)
        if m == "howled":
            ax.set_ylim(0, 1.05)
    fig.suptitle("Held-out test files, audio-only policies (mean +/- std across files)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tuning(tuning: list[dict], chosen: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for fam, color, key in (("pomdp", POLICY_COLORS["pomdp"], "tau"),
                            ("rule", POLICY_COLORS["rule"], "q")):
        pts = sorted((t for t in tuning if t["family"] == fam), key=lambda t: t["param"])
        x = [t["false_cuts_mean"] for t in pts]
        y = [t["howled_mean"] for t in pts]
        ax.plot(x, y, "o-", color=color, label=f"{fam} ({key} sweep)")
        for t in pts:
            ax.annotate(f"{t['param']:g}", (t["false_cuts_mean"], t["howled_mean"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7, color=color)
        c = min(pts, key=lambda t: abs(t["param"] - chosen[fam]))
        ax.scatter([c["false_cuts_mean"]], [c["howled_mean"]], s=180, facecolors="none",
                   edgecolors=color, linewidths=2, label=f"{fam} chosen (best reward)")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("false cuts per clip (symlog)")
    ax.set_ylabel("howl rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Tuning on training clips: safety vs false alarms (lower-left is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_features_by_state(observation: Path, out_path: Path):
    d = np.load(observation)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for f, ax in enumerate(axes.flat):
        allv = np.concatenate([d[f"sample_{s}"][:, f] for s in STATE_NAMES])
        lo, hi = np.percentile(allv, [1, 99])
        bins = np.linspace(lo, hi, 40)
        for s, color in zip(STATE_NAMES, STATE_COLORS):
            ax.hist(np.clip(d[f"sample_{s}"][:, f], lo, hi), bins=bins, density=True,
                    histtype="step", linewidth=1.5, color=color, label=s)
        ax.set_title(feat.FEATURE_NAMES[f], fontsize=10)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Audio features by hidden state (training clips): howling separates, "
                 "the pre-howl states barely do")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--transition", type=Path, required=True)
    ap.add_argument("--observation", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--example-clip", default=None,
                    help="clip for Figure 1 (default: first test clip the POMDP caught "
                         "after cutting, else the first test clip)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ev = ev_mod.evaluate(args.hsi_root, args.transition, args.observation,
                         tuple(args.thresholds_db), keep_series=True, jobs=args.jobs)
    ev_mod.print_table(ev["table"], "held-out test: mean +/- std of per-file means")

    full = ev["results"]["pomdp"]
    by_clip = {r["clip"]: r for res in full.values() for r in res}
    rows_out = []
    for s_idx, res in sorted(full.items()):
        leads = [r["lead_time"] for r in res if r["lead_time"] is not None]
        rows_out.append({"source": f"instr_{s_idx:03d}", "n_clips": len(res),
                         "howl_rate": float(np.mean([r["howled"] for r in res])),
                         "mean_lead_s": float(np.mean(leads)) if leads else float("nan"),
                         "mean_false_cuts": float(np.mean([r["false_cuts"] for r in res])),
                         "mean_gain_lost_db": float(np.mean([r["gain_lost_db"] for r in res])),
                         "mean_reward": float(np.mean([r["reward"] for r in res]))})
    write_csv(args.out_dir / "scores_single_instrument.csv", rows_out)
    write_csv(args.out_dir / "baselines_single_instrument.csv",
              [dict(r, tau=ev["tau"], rule_q=ev["rule_q"]) for r in ev["table"]])
    write_csv(args.out_dir / "tuning_single_instrument.csv", ev["tuning"])

    example = args.example_clip
    if example is None:
        caught = [c for c, r in by_clip.items() if not r["howled"] and r["n_cuts"] > 0]
        example = caught[0] if caught else next(iter(by_clip))
    plot_clip_trajectory(by_clip[example], example, args.out_dir / "fig1_clip_trajectory.png")
    plot_policy_comparison(ev["table"], args.out_dir / "fig2_policy_comparison.png")
    plot_tuning(ev["tuning"], {"pomdp": ev["tau"], "rule": ev["rule_q"]},
                args.out_dir / "fig3_tuning_tradeoff.png")
    plot_features_by_state(args.observation, args.out_dir / "fig4_features_by_state.png")
    print(f"figures saved to {args.out_dir} (example clip {example})")


if __name__ == "__main__":
    main()

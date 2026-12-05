"""Full comparison of the two late-biased models (sweep_window_gaps_latebias.py)
against the best-accuracy model found by the plain legit%-maximizing sweep
(sweep_window_gaps.py), at fixed tau for each. Reuses the already-built
transition_f*_g*.npz / observation_f*_g*.npz models -- does not rebuild anything.

Saves, per model: the before-ramp/legit/too-late/never counts and percentages,
howl rate, reward, gain lost, lead time, and the distribution of how late the
"too late" actions were relative to the true howl onset (mean/median/min/max
plus a histogram) -- none of which sweep_window_gaps*.py persists to disk.

Usage:
    ../.venv/bin/python compare_late_vs_accuracy.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument_window as ev_mod  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402
from sweep_window_gaps import legit_breakdown  # noqa: E402

CONFIGS = [
    ("late-bias", 100, 25, 0.001),
    ("late-bias", 100, 50, 0.005),
    ("best-accuracy", 175, 25, 0.001),
]

LATENESS_BINS = [0, 0.5, 1, 2, 3, 5, 10, np.inf]


def evaluate_one(hsi_root: Path, model_dir: Path, label: str, frame_ms: float, gap_ms: float,
                 tau: float, rows_by_clip: dict, jobs=None) -> dict:
    cfg = FeatureWindow(frame_ms, frame_ms + gap_ms)
    tag = f"f{frame_ms:g}_g{gap_ms:g}"
    trans_path = model_dir / f"transition_{tag}.npz"
    obs_path = model_dir / f"observation_{tag}.npz"
    pomdp_ns = hsi_pomdp_window.build(cfg)
    P, Q, obs, rule_levels, rule_q = ev_mod.load_models(trans_path, obs_path, cfg, pomdp_ns)
    window_spec = (frame_ms, frame_ms + gap_ms)
    test = ev_mod.split_rows(hsi_root, "test")

    policy = pomdp_ns.QMDPPolicy(Q, P, obs, tau=tau)
    results = ev_mod.run_all(test, hsi_root, {"pomdp": policy}, window_spec, keep_series=True,
                             jobs=jobs)
    agg = ev_mod.summarise(results["pomdp"])
    n_total, n_before, n_legit, n_late, n_never = legit_breakdown(
        results["pomdp"], rows_by_clip, pomdp_ns)

    lateness = []
    for s_idx, clips in results["pomdp"].items():
        for r in clips:
            idx = np.nonzero(r["actions"] != pomdp_ns.KEEP)[0]
            if len(idx) == 0:
                continue
            first_t = r["times"][idx[0]]
            row = rows_by_clip[r["clip"]]
            rs = float(row["ramp_start_s"])
            to = r["true_onset"]
            if first_t < rs or to is None or first_t < to:
                continue
            lateness.append(first_t - to)
    lateness = np.array(lateness)
    hist, _ = np.histogram(lateness, bins=LATENESS_BINS) if len(lateness) else (
        np.zeros(len(LATENESS_BINS) - 1, dtype=int), None)

    row_out = {
        "label": label, "frame_ms": frame_ms, "gap_ms": gap_ms, "hop_ms": frame_ms + gap_ms,
        "tau": tau, "n_total": n_total,
        "n_before_ramp": n_before, "pct_before_ramp": 100 * n_before / n_total,
        "n_legit": n_legit, "pct_legit": 100 * n_legit / n_total,
        "n_too_late": n_late, "pct_too_late": 100 * n_late / n_total,
        "n_never": n_never,
        "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
        "gain_lost_db": agg["gain_lost_db_mean"], "lead_time_s": agg["lead_time_mean"],
        "lateness_mean_s": float(lateness.mean()) if len(lateness) else "",
        "lateness_median_s": float(np.median(lateness)) if len(lateness) else "",
        "lateness_min_s": float(lateness.min()) if len(lateness) else "",
        "lateness_max_s": float(lateness.max()) if len(lateness) else "",
        "lateness_std_s": float(lateness.std()) if len(lateness) else "",
    }
    for i in range(len(LATENESS_BINS) - 1):
        lo, hi = LATENESS_BINS[i], LATENESS_BINS[i + 1]
        key = f"lateness_n_{lo:g}to{hi:g}s" if hi != np.inf else f"lateness_n_gt{lo:g}s"
        row_out[key] = int(hist[i])
    return row_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_clip = {row["clip"]: row for row in gt.load_qc_report(args.hsi_root)}
    out_rows = []
    for label, frame_ms, gap_ms, tau in CONFIGS:
        print(f"\n### {label} frame={frame_ms} gap={gap_ms} tau={tau} ###")
        out_rows.append(evaluate_one(args.hsi_root, args.model_dir, label, frame_ms, gap_ms, tau,
                                     rows_by_clip, jobs=args.jobs))

    out_csv = args.out_dir / "late_vs_accuracy_comparison.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()

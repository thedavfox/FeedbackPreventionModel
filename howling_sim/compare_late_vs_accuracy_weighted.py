"""Re-reports the same three models as compare_late_vs_accuracy.py (late-bias
100/25/125, late-bias 100/50/150, best-accuracy 175/25/200), but using
sweep_window_gaps.legit_breakdown_per_track instead of legit_breakdown: every
source track counts equally, instead of every clip counting equally (which
silently overweights tracks that happened to get more "ok" renders after QC).
Reuses the already-built transition_f*_g*.npz / observation_f*_g*.npz models.

Usage:
    ../.venv/bin/python compare_late_vs_accuracy_weighted.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument_window as ev_mod  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402
from sweep_window_gaps import legit_breakdown, legit_breakdown_per_track  # noqa: E402

CONFIGS = [
    ("late-bias", 100, 25, 0.001),
    ("late-bias", 100, 50, 0.005),
    ("best-accuracy", 175, 25, 0.001),
]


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

    n_total, n_before, n_legit, n_late, n_never = legit_breakdown(results["pomdp"], rows_by_clip,
                                                                  pomdp_ns)
    weighted = legit_breakdown_per_track(results["pomdp"], rows_by_clip, pomdp_ns)

    return {
        "label": label, "frame_ms": frame_ms, "gap_ms": gap_ms, "hop_ms": frame_ms + gap_ms,
        "tau": tau, "n_clips": n_total, "n_tracks": weighted["n_tracks"],
        "flat_pct_before_ramp": 100 * n_before / n_total,
        "flat_pct_legit": 100 * n_legit / n_total,
        "flat_pct_too_late": 100 * n_late / n_total,
        "weighted_pct_before_ramp": weighted["pct_before_ramp"],
        "weighted_pct_legit": weighted["pct_legit"],
        "weighted_pct_too_late": weighted["pct_too_late"],
    }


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
        row = evaluate_one(args.hsi_root, args.model_dir, label, frame_ms, gap_ms, tau,
                           rows_by_clip, jobs=args.jobs)
        out_rows.append(row)
        print(f"  flat:     before={row['flat_pct_before_ramp']:.1f}% "
              f"legit={row['flat_pct_legit']:.1f}% late={row['flat_pct_too_late']:.1f}%")
        print(f"  weighted: before={row['weighted_pct_before_ramp']:.1f}% "
              f"legit={row['weighted_pct_legit']:.1f}% late={row['weighted_pct_too_late']:.1f}%  "
              f"({row['n_tracks']} tracks, {row['n_clips']} clips)")

    out_csv = args.out_dir / "late_vs_accuracy_comparison_weighted.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()

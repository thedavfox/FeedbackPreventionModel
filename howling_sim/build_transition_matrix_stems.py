"""Train/test-split-aware transition matrix builder for the stems (HCS)
dataset, mirroring build_transition_matrix_window.py as closely as possible.

build_transition_matrix.py (the original, pre-dataset-expansion script) has
no train/test filtering at all -- it scans every mic'd clip it finds. That
was fine when it was the only consumer of this data, but now that there's a
real train/test split (assign_stems_split.py, by BEAT -- see hcs_ground_truth.
py's docstring for why track-level splitting isn't safe here), transition
counts need to be restricted to TRAIN clips only, same discipline as the
single-instrument pipeline. margin_curve/to_states themselves are reused
UNCHANGED from build_transition_matrix.py.

Usage:
    ../.venv/bin/python build_transition_matrix_stems.py \
        --hcs-root ../Howling_Corrupted_Stems_HCS --window-ms 100 --gap-ms 25 \
        --out transition_hcs_f100_g25.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402


def transition_counts(hcs_root: Path, rows, cfg: FeatureWindow,
                      thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    k = len(STATE_NAMES)
    counts = np.zeros((k, k), dtype=np.int64)
    for row in rows:
        states = gt.decision_states(hcs_root, row, cfg, thresholds_db)
        np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--window-ms", type=float, required=True)
    ap.add_argument("--gap-ms", type=float, default=0.0)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--split", choices=["train", "test", "all"], default="train")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = FeatureWindow(args.window_ms, args.window_ms + args.gap_ms)

    beat_splits = gt.load_beat_splits(args.hcs_root)
    rows = [r for r in gt.load_qc_report(args.hcs_root) if r["status"] == "ok"
            and (args.split == "all" or gt.clip_split(r, beat_splits) == args.split)]
    if not rows:
        raise SystemExit(f"no 'ok' clips found under {args.hcs_root} for split={args.split!r}")

    counts = transition_counts(args.hcs_root, rows, cfg, tuple(args.thresholds_db))
    smoothed = counts + 1
    P = smoothed / smoothed.sum(axis=1, keepdims=True)

    print(f"{cfg}  split={args.split}  {len(rows)} clips, {counts.sum()} transitions")
    print("P (keep action):\n", np.round(P, 4))

    if args.out:
        np.savez(args.out, P=P, counts=counts, states=STATE_NAMES,
                 thresholds_db=args.thresholds_db, hop_ms=cfg.HOP_MS)
        print("saved to", args.out)


if __name__ == "__main__":
    main()

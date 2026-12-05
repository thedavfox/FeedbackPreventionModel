"""Parameterised version of build_transition_matrix_single_w75.py: takes
--window-ms instead of being hardcoded to one size.

Usage:
    ../.venv/bin/python build_transition_matrix_window.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --window-ms 75 \
        --out transition_matrix_w75ms.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB  # noqa: E402
import hsi_ground_truth_window as gt  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402


def transition_counts(rows, cfg, thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    k = len(STATE_NAMES)
    counts = np.zeros((k, k), dtype=np.int64)
    for row in rows:
        states = gt.decision_states(row, cfg, thresholds_db)
        np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--window-ms", type=float, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--split", choices=["train", "test", "all"], default="train")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = FeatureWindow(args.window_ms)

    sources = gt.load_sources(args.hsi_root)
    rows = [r for r in gt.load_qc_report(args.hsi_root) if r["status"] == "ok"
            and (args.split == "all" or gt.clip_split(r, sources) == args.split)]
    if not rows:
        raise SystemExit(f"no 'ok' clips found under {args.hsi_root} for split={args.split!r}")

    counts = transition_counts(rows, cfg, tuple(args.thresholds_db))
    smoothed = counts + 1
    P = smoothed / smoothed.sum(axis=1, keepdims=True)

    print(f"window={cfg.FRAME_MS:g}ms  {len(rows)} clips, {counts.sum()} transitions")
    print("P (keep action):\n", np.round(P, 4))

    if args.out:
        np.savez(args.out, P=P, counts=counts, states=STATE_NAMES,
                 thresholds_db=args.thresholds_db, hop_ms=cfg.HOP_MS)
        print("saved to", args.out)


if __name__ == "__main__":
    main()

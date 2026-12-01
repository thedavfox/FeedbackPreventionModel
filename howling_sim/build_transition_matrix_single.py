"""Estimate the 4-state Markov transition matrix for the single-instrument
POMDP (action = 'keep current gain'), using the exact ground-truth margin
curve reconstructed by hsi_ground_truth.py (no audio, no RIRs needed --
every clip's gain trajectory is fully described by its qc_report.csv row).

Only 'ok' clips are used: 'no_howl'/'wrong_peak' clips never reached a clean
howling state at the predicted frequency, so their margin curve wouldn't
mean what we think it means.

This is the "keep" action's transition matrix. The 'cut gain' action has no
observed data (the generator never cuts gain mid-clip) so its transition
matrix is modelled analytically in hsi_pomdp.py by shifting severity down
from this same P_keep -- see CUT_LEVELS there.

Usage:
    ../.venv/bin/python build_transition_matrix_single.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --hop-ms 10 \
        --out transition_matrix_single.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--hop-ms", type=float, default=10.0)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--split", choices=["train", "test", "all"], default="train",
                     help="which sources.csv split to estimate from (default: train only)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = gt.load_qc_report(args.hsi_root)
    sources = gt.load_sources(args.hsi_root)

    k = len(STATE_NAMES)
    counts = np.zeros((k, k), dtype=np.int64)
    n_clips = 0

    for row in rows:
        if row["status"] != "ok":
            continue
        if args.split != "all" and gt.clip_split(row, sources) != args.split:
            continue
        states = gt.states_for_clip(row, thresholds_db=tuple(args.thresholds_db))
        hop = max(1, int(round(args.hop_ms * gt.FS / 1000)))
        frame_states = states[::hop]
        np.add.at(counts, (frame_states[:-1], frame_states[1:]), 1)
        n_clips += 1

    if n_clips == 0:
        raise SystemExit(f"no 'ok' clips found under {args.hsi_root} for split={args.split!r}")

    smoothed = counts + 1   # Laplace smoothing: no row should be all-zero
    P = smoothed / smoothed.sum(axis=1, keepdims=True)

    print(f"{n_clips} clips, {counts.sum()} transitions")
    print("states:", STATE_NAMES)
    print("counts:\n", counts)
    print("P (keep action):\n", np.round(P, 4))

    if args.out:
        np.savez(args.out, P=P, counts=counts, states=STATE_NAMES,
                 thresholds_db=args.thresholds_db, hop_ms=args.hop_ms)
        print("saved to", args.out)


if __name__ == "__main__":
    main()

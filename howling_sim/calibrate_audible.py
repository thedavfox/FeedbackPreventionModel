"""Calibrate the audible-state thresholds (hsi_audible.EMERGING_DB, LOUD_DB)
on training clips with no intervention: the howl rise R before the gain ramp
starts (no howl) and after the margin-based onset (howl present).

Usage:
    ../.venv/bin/python calibrate_audible.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument as ev  # noqa: E402
import hsi_live as live  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402

N_CLIPS = 120


def _one(args):
    row, root, src = args
    r = live.simulate_closed_loop(row, root, src, pomdp.NeverCutPolicy())
    t, rise = r["times"], r["howl_rise_db"]
    ramp = float(row["ramp_start_s"])
    onset = r["true_onset"]
    return (rise[t < ramp - 0.2], rise[(t > onset) & (t < onset + 1.0)],
            rise[t > onset + 2.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    args = ap.parse_args()
    train = ev.split_rows(args.hsi_root, "train")
    sel = train[::max(1, len(train) // N_CLIPS)][:N_CLIPS]
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_one, [(r, args.hsi_root, f) for r, f in sel]))
    pre, early, late = (np.concatenate([p[i] for p in parts]) for i in range(3))
    q = [5, 25, 50, 75, 95, 99]
    for name, x in (("before ramp (no howl)", pre), ("0-1 s after onset", early),
                    ("> 2 s after onset", late)):
        print(f"{name:24s} n={len(x):6d}  R percentiles {q}: "
              + " ".join(f"{v:6.1f}" for v in np.percentile(x, q)))


if __name__ == "__main__":
    main()

"""Evaluate the single-instrument QMDP policy on the held-out TEST clips,
with the policy's gain cuts genuinely closed-loop (see hsi_live.py): every
cut is applied to the real simulator, so later observations actually reflect
earlier actions, not just a post-hoc score against a fixed recording.

Score per test clip (status == 'ok'): howled (did the realised loop still
reach the 'howling' state), lead time (true onset minus the time of the
agent's first cut), and total gain lost (dB, cumulative cuts by clip end).
Aggregated PER SOURCE FILE first and then across files -- pooling all clips
as if independent overstates confidence and, since QC survival differs per
file, silently reweights the result toward whichever file kept more clips.

Usage:
    ../.venv/bin/python evaluate_single_instrument.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --transition transition_matrix_single.npz \
        --observation observation_model_single.npz
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_live as live  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--transition", type=Path, required=True)
    ap.add_argument("--observation", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    args = ap.parse_args()

    trans = np.load(args.transition)
    obs_model = np.load(args.observation)
    P = pomdp.build_transition_models(trans["P"])
    Q = pomdp.value_iteration(P)
    means, stds = obs_model["means"], obs_model["stds"]

    rows = gt.load_qc_report(args.hsi_root)
    sources = gt.load_sources_full(args.hsi_root)

    per_file = defaultdict(list)
    for row in rows:
        s_idx = gt.source_index(row["clip"])
        src = sources[f"instr_{s_idx:03d}.wav"]
        if row["status"] != "ok" or src["split"] != "test":
            continue
        result = live.simulate_closed_loop(row, args.hsi_root, src["original_file"],
                                           Q, means, stds, P, tuple(args.thresholds_db))
        per_file[s_idx].append(result)

    if not per_file:
        raise SystemExit(f"no test 'ok' clips found under {args.hsi_root}")

    howl_rates, leads, gains_lost = [], [], []
    print(f"{len(per_file)} held-out source files, {sum(len(v) for v in per_file.values())} clips\n")
    for s_idx, results in sorted(per_file.items()):
        howl_rate = np.mean([r["howled"] for r in results])
        leads_f = [r["lead_time"] for r in results if r["lead_time"] is not None]
        gain_f = np.mean([r["gain_lost_db"] for r in results])
        cuts_f = np.mean([r["n_cuts"] for r in results])
        howl_rates.append(howl_rate)
        gains_lost.append(gain_f)
        if leads_f:
            leads.append(np.mean(leads_f))
        print(f"instr_{s_idx:03d}  n={len(results):3d}  howl_rate={howl_rate:.2f}  "
              f"mean_lead_s={np.mean(leads_f) if leads_f else float('nan'):6.2f}  "
              f"gain_lost_db={gain_f:6.1f}  mean_cuts={cuts_f:5.1f}")

    print(f"\n=== across {len(per_file)} held-out files (mean +/- std of per-file means) ===")
    print(f"howling rate:  {np.mean(howl_rates):.3f} +/- {np.std(howl_rates):.3f}")
    if leads:
        print(f"lead time (s): {np.mean(leads):.2f} +/- {np.std(leads):.2f}  "
              f"(positive = caught before natural onset)")
    print(f"gain lost (dB): {np.mean(gains_lost):.1f} +/- {np.std(gains_lost):.1f}")


if __name__ == "__main__":
    main()

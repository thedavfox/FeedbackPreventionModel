"""Estimate the observation model for the single-instrument POMDP.

For every TRAIN 'ok' clip: extract (howl_score, loop_score, howl_growth_rate)
per frame (hsi_features.py), plus the agent's own known applied gain
(hsi_ground_truth.gain_curve -- a real input, not inferred from audio: the
agent is the mixer, so it knows its own fader setting exactly). Label each
frame's true hidden state from the ground truth margin curve
(hsi_ground_truth.py; margin uses the clip's own randomised msg_db, which is
NEVER given to the observation model -- it has to be inferred from gain +
audio, same as a real room's unknown feedback margin would), and fit a
diagonal Gaussian per state over the 4 features.

Usage:
    ../.venv/bin/python build_observation_model_single.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --out observation_model_single.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_features as feat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = gt.load_qc_report(args.hsi_root)
    sources = gt.load_sources(args.hsi_root)

    k = len(STATE_NAMES)
    buckets = [[] for _ in range(k)]   # per state: list of [howl, loop, trend] rows

    n_clips = 0
    for row in rows:
        if row["status"] != "ok" or gt.clip_split(row, sources) != "train":
            continue
        wav_path = args.hsi_root / "Music" / f"{row['clip']}.wav"
        if not wav_path.exists():
            continue
        times, howl, loop, growth = feat.extract_features_for_clip(wav_path)
        margin = gt.margin_curve(row)
        gain = gt.gain_curve(row)
        sample_idx = (times * feat.FS).astype(int).clip(max=len(margin) - 1)
        states = gt.to_states(margin[sample_idx], tuple(args.thresholds_db))
        known_gain = gain[sample_idx]
        for s in range(k):
            m = states == s
            if m.any():
                buckets[s].append(np.column_stack([howl[m], loop[m], growth[m], known_gain[m]]))
        n_clips += 1

    if n_clips == 0:
        raise SystemExit(f"no train 'ok' clips with audio found under {args.hsi_root}")

    n_feat = 4
    means = np.zeros((k, n_feat))
    stds = np.zeros((k, n_feat))
    counts = np.zeros(k, dtype=np.int64)
    for s in range(k):
        if not buckets[s]:
            print(f"WARNING: state {STATE_NAMES[s]!r} never observed in training data; "
                  f"falling back to the overall mean/std")
            continue
        data = np.concatenate(buckets[s], axis=0)
        means[s] = data.mean(axis=0)
        stds[s] = data.std(axis=0) + 1e-6
        counts[s] = len(data)

    empty = counts == 0
    if empty.any() and not empty.all():
        means[empty] = means[~empty].mean(axis=0)
        stds[empty] = stds[~empty].mean(axis=0)

    print(f"{n_clips} clips")
    for s in range(k):
        print(f"{STATE_NAMES[s]:15s} n={counts[s]:7d}  "
              f"howl_score mean/std = {means[s,0]:6.2f}/{stds[s,0]:5.2f}  "
              f"loop_score mean/std = {means[s,1]:6.3f}/{stds[s,1]:5.3f}  "
              f"howl_growth mean/std = {means[s,2]:6.2f}/{stds[s,2]:5.2f}  "
              f"known_gain mean/std = {means[s,3]:6.2f}/{stds[s,3]:5.2f}")

    np.savez(args.out, means=means, stds=stds, counts=counts, states=STATE_NAMES,
             feature_names=["howl_score", "loop_score", "howl_growth_rate", "known_gain_db"])
    print("saved to", args.out)


if __name__ == "__main__":
    main()

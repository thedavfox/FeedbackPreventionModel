"""Train-split observation-model builder for the stems (HCS) dataset,
mirroring build_observation_model_window.py as closely as possible.

The one real difference from the single-instrument version: each clip
contributes 1 or 2 channels' worth of feature rows per decision step (every
mic'd channel, pooled together -- see hcs_pomdp.MultiChannelNaiveBayesObs's
docstring for why pooling, not per-slot, is correct), plus a coupling-feature
row per decision step for 2-mic clips only (1-mic clips have nothing to
couple).

Usage:
    ../.venv/bin/python build_observation_model_stems.py \
        --hcs-root ../Howling_Corrupted_Stems_HCS --window-ms 100 --gap-ms 25 \
        --out observation_hcs_f100_g25.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
import hcs_features as feat  # noqa: E402
from hcs_pomdp import MultiChannelNaiveBayesObs, HOWLING, N_BINS  # noqa: E402
from hsi_features_window import FeatureWindow, FEATURE_NAMES  # noqa: E402

RULE_LEVELS = np.linspace(0.02, 0.5, 13)
SAMPLE_PER_STATE = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--window-ms", type=float, required=True)
    ap.add_argument("--gap-ms", type=float, default=0.0)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--n-bins", type=int, default=N_BINS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = FeatureWindow(args.window_ms, args.window_ms + args.gap_ms)

    beat_splits = gt.load_beat_splits(args.hcs_root)
    k = len(STATE_NAMES)
    channel_buckets = [[] for _ in range(k)]
    coupling_buckets = [[] for _ in range(k)]
    n_clips = n_1mic = n_2mic = 0

    for row in gt.load_qc_report(args.hcs_root):
        if row["status"] != "ok" or gt.clip_split(row, beat_splits) != "train":
            continue
        obs_list = feat.extract_features_for_clip(args.hcs_root, row, cfg)
        states = gt.decision_states(args.hcs_root, row, cfg, tuple(args.thresholds_db))
        for o, s in zip(obs_list, states):
            for ch in o.channels:
                channel_buckets[s].append(ch)
            if o.coupling is not None:
                coupling_buckets[s].append([o.coupling])
        n_clips += 1
        n_2mic += len(obs_list[0]) == 2
        n_1mic += len(obs_list[0]) == 1
        print(f"  {n_clips} clips", end="\r", flush=True)
    if n_clips == 0:
        raise SystemExit(f"no train 'ok' clips with audio found under {args.hcs_root}")

    channel_by_state = [np.array(b) if b else np.zeros((0, len(FEATURE_NAMES)))
                        for b in channel_buckets]
    coupling_by_state = [np.array(b) if b else np.zeros((0, 1)) for b in coupling_buckets]
    model = MultiChannelNaiveBayesObs.fit(channel_by_state, coupling_by_state, FEATURE_NAMES,
                                          n_bins=args.n_bins)

    print(f"\n{cfg}  {n_clips} train clips ({n_1mic} 1-mic, {n_2mic} 2-mic)")
    for s in range(k):
        med = (np.median(channel_by_state[s], axis=0) if len(channel_by_state[s])
               else np.full(len(FEATURE_NAMES), np.nan))
        cmed = np.median(coupling_by_state[s]) if len(coupling_by_state[s]) else np.nan
        print(f"{STATE_NAMES[s]:15s} n_channel_rows={len(channel_by_state[s]):7d}  "
              f"n_coupling_rows={len(coupling_by_state[s]):6d}  median "
              + "  ".join(f"{n}={v:6.2f}" for n, v in zip(FEATURE_NAMES, med))
              + f"  coupling={cmed:6.1f}")

    rng = np.random.default_rng(0)
    samples = {f"sample_{STATE_NAMES[s]}":
               channel_by_state[s][rng.permutation(max(len(channel_by_state[s]), 1))[
                   :SAMPLE_PER_STATE]] for s in range(k)}
    howl_channel = channel_by_state[HOWLING]
    rule_quantiles = (np.quantile(howl_channel, RULE_LEVELS, axis=0) if len(howl_channel)
                      else np.full((len(RULE_LEVELS), len(FEATURE_NAMES)), np.nan))
    model.save(args.out, hop_ms=cfg.HOP_MS, states=STATE_NAMES, rule_levels=RULE_LEVELS,
              rule_quantiles=rule_quantiles, **samples)
    print("saved to", args.out)


if __name__ == "__main__":
    main()

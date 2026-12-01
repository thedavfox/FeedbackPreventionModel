"""Estimate the audio-only observation model for the single-instrument POMDP.

For every TRAIN 'ok' clip: run the causal howl-feature extractor
(hsi_features.py: papr, phpr, pnpr, ipmp, imsd, slope) on the decision clock,
label each step with its true hidden state from the ground-truth margin
(hsi_ground_truth.decision_states; the room's msg_db is never an input), and
fit per-state, per-feature histograms on shared quantile bins
(hsi_pomdp.NaiveBayesObs).

Also saved, for evaluation and figures:
  * rule_levels / rule_quantiles: quantiles of each feature over 'howling'
    steps, used to build the threshold-rule baseline's candidate thresholds;
  * sample_<state>: a random subsample of feature vectors per state.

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
import hsi_features as feat  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402

RULE_LEVELS = np.linspace(0.02, 0.5, 13)
SAMPLE_PER_STATE = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--n-bins", type=int, default=pomdp.N_BINS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sources = gt.load_sources(args.hsi_root)
    k = len(STATE_NAMES)
    buckets = [[] for _ in range(k)]
    n_clips = 0
    for row in gt.load_qc_report(args.hsi_root):
        if row["status"] != "ok" or gt.clip_split(row, sources) != "train":
            continue
        wav_path = args.hsi_root / "Music" / f"{row['clip']}.wav"
        if not wav_path.exists():
            continue
        obs = feat.extract_features_for_clip(wav_path)
        states = gt.decision_states(row, tuple(args.thresholds_db))
        for s in range(k):
            buckets[s].append(obs[states == s])
        n_clips += 1
        print(f"  {n_clips} clips", end="\r", flush=True)
    if n_clips == 0:
        raise SystemExit(f"no train 'ok' clips with audio found under {args.hsi_root}")

    by_state = [np.concatenate(b, axis=0) for b in buckets]
    model = pomdp.NaiveBayesObs.fit(by_state, feat.FEATURE_NAMES, n_bins=args.n_bins)

    print(f"\n{n_clips} clips, features {feat.FEATURE_NAMES}")
    for s in range(k):
        med = np.median(by_state[s], axis=0) if len(by_state[s]) else np.full(len(feat.FEATURE_NAMES), np.nan)
        print(f"{STATE_NAMES[s]:15s} n={len(by_state[s]):7d}  median "
              + "  ".join(f"{n}={v:6.2f}" for n, v in zip(feat.FEATURE_NAMES, med)))

    rng = np.random.default_rng(0)
    samples = {f"sample_{STATE_NAMES[s]}": by_state[s][rng.permutation(len(by_state[s]))[:SAMPLE_PER_STATE]]
               for s in range(k)}
    model.save(args.out, hop_ms=feat.HOP_MS, counts=model.counts, states=STATE_NAMES,
               rule_levels=RULE_LEVELS,
               rule_quantiles=np.quantile(by_state[pomdp.HOWLING], RULE_LEVELS, axis=0),
               **samples)
    print("saved to", args.out)


if __name__ == "__main__":
    main()

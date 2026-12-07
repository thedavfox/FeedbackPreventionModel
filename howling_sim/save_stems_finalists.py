"""Saves full deep-dive results (counts, lateness distribution, per-beat
weighted breakdown) for the two stems finalist configs (150/25 tau=0.001,
175/25 tau=0.002), mirroring compare_late_vs_accuracy.py, and exports a few
example clips where the POMDP caught it in the legit window plus never-cut
would have howled.

Audio caveat (NOT a true closed-loop re-simulation -- see hcs_live.py's
docstring): the "success" audio is the recorded no-intervention mic file,
attenuated by the cumulative broadband cut starting exactly at the decision
sample -- the same approximation _score() already assumes when scoring a
cut's effect analytically. It sonifies what our own reward model assumes
happened, not a physically re-simulated suppression.

Usage:
    ../.venv/bin/python save_stems_finalists.py \
        --hcs-root ../Howling_Corrupted_Stems_HCS --model-dir . \
        --out-dir ../results --n-examples 5
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_stems as ev  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
import hcs_pomdp as hp  # noqa: E402
from hsi_features_window import FeatureWindow, load_mono  # noqa: E402
from hsi_pomdp import KEEP, CUT, NeverCutPolicy  # noqa: E402
from sweep_stems_windows import legit_breakdown, legit_breakdown_per_beat  # noqa: E402

FINALISTS = [("150/25/175", 150, 25, 0.001), ("175/25/200", 175, 25, 0.002)]
FS = 16000


def export_example(hcs_root, row, res, out_dir, fs=FS):
    mic_stems = gt.mic_stems_for_clip(hcs_root, row)
    folder = "Music" if row["status"] == "ok" else "Rejected"
    clip_dir = hcs_root / folder / row["clip"]
    idx = np.nonzero(res["actions"] != KEEP)[0]
    first_cut_sample = int(res["times"][idx[0]] * fs)
    cum_db_final = res["gain_lost_db"]

    for stem in mic_stems:
        y = load_mono(clip_dir / stem)
        wavfile.write(out_dir / f"{row['clip']}_{stem.replace('.wav','')}_never_cut_howls.wav",
                     fs, y.astype(np.float32))
        y_cut = y.copy()
        y_cut[first_cut_sample:] *= 10 ** (-cum_db_final / 20)
        wavfile.write(out_dir / f"{row['clip']}_{stem.replace('.wav','')}_pomdp_success_approx.wav",
                     fs, y_cut.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--n-examples", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = args.out_dir / "audio_examples_stems"
    audio_dir.mkdir(parents=True, exist_ok=True)

    beat_splits = gt.load_beat_splits(args.hcs_root)
    out_rows = []

    for label, window_ms, gap_ms, tau in FINALISTS:
        cfg = FeatureWindow(window_ms, window_ms + gap_ms)
        tag = f"f{window_ms:g}_g{gap_ms:g}"
        trans_path = args.model_dir / f"transition_hcs_{tag}.npz"
        obs_path = args.model_dir / f"observation_hcs_{tag}.npz"
        ns, P, Q, obs, rule_levels, rule_q = ev.load_models(trans_path, obs_path, cfg)
        test = ev.split_rows(args.hcs_root, beat_splits, "test")

        policy = hp.QMDPPolicy(Q, P, obs, tau=tau)
        print(f"\n### {label} tau={tau} ###")
        results = ev.run_all(test, args.hcs_root, {"pomdp": policy}, cfg, ns.DT_S, jobs=args.jobs)
        agg = ev.summarise(results["pomdp"])
        n_total, n_before, n_legit, n_late, n_never = legit_breakdown(results["pomdp"])
        weighted = legit_breakdown_per_beat(results["pomdp"])

        lateness = []
        for beat, clips in results["pomdp"].items():
            for r in clips:
                idx = np.nonzero(r["actions"] != KEEP)[0]
                if len(idx) == 0:
                    continue
                first_t = r["times"][idx[0]]
                if first_t < r["ramp_start_s"] or r["true_onset"] is None or first_t < r["true_onset"]:
                    continue
                lateness.append(first_t - r["true_onset"])
        lateness = np.array(lateness)

        row_out = {
            "label": label, "window_ms": window_ms, "gap_ms": gap_ms, "tau": tau,
            "n_clips": n_total, "n_beats": weighted["n_beats"],
            "n_before_ramp": n_before, "n_legit": n_legit, "n_too_late": n_late, "n_never": n_never,
            "flat_pct_before_ramp": 100 * n_before / n_total, "flat_pct_legit": 100 * n_legit / n_total,
            "flat_pct_too_late": 100 * n_late / n_total,
            "weighted_pct_before_ramp": weighted["pct_before_ramp"],
            "weighted_pct_legit": weighted["pct_legit"],
            "weighted_pct_too_late": weighted["pct_too_late"],
            "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
            "gain_lost_db": agg["gain_lost_db_mean"],
            "lateness_mean_s": float(lateness.mean()) if len(lateness) else "",
            "lateness_median_s": float(np.median(lateness)) if len(lateness) else "",
            "lateness_max_s": float(lateness.max()) if len(lateness) else "",
        }
        out_rows.append(row_out)
        print(f"  legit={row_out['weighted_pct_legit']:.1f}% before={row_out['weighted_pct_before_ramp']:.1f}% "
              f"late={row_out['weighted_pct_too_late']:.1f}%  howl={100*row_out['howl_rate']:.1f}% "
              f"reward={row_out['reward']:.1f}")

        if label == "150/25/175":   # export audio examples from our top pick
            found = 0
            rows_by_clip = {row["clip"]: row for row in test}
            for beat, clips in results["pomdp"].items():
                for r in clips:
                    if found >= args.n_examples:
                        break
                    idx = np.nonzero(r["actions"] != KEEP)[0]
                    if len(idx) == 0:
                        continue
                    first_t = r["times"][idx[0]]
                    to = r["true_onset"]
                    if to is None or not (r["ramp_start_s"] <= first_t < to):
                        continue
                    row = rows_by_clip[r["clip"]]
                    export_example(args.hcs_root, row, r, audio_dir)
                    print(f"  exported example: {r['clip']} (caught at {first_t:.2f}s, "
                          f"true_onset={to:.2f}s)")
                    found += 1
                if found >= args.n_examples:
                    break

    out_csv = args.out_dir / "stems_finalists_comparison.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nsaved {out_csv}")
    print(f"saved audio examples to {audio_dir}")


if __name__ == "__main__":
    main()

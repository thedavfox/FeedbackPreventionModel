"""Finer tau tuning for the 200ms-window POMDP specifically, using the
models already built by sweep_window_sizes.py (transition_w200ms.npz,
observation_w200ms.npz). The original sweep only tried 8 tau values and
picked the max-train-reward one (0.01) without looking at the legitimacy
breakdown -- which matters here because we've now seen reward alone can be
won by a degenerate "always cut immediately" policy (see window=400ms:
best reward, 0% legit detections). So this sweeps a much finer tau grid and
reports reward AND legit% together for every candidate, on BOTH the
training tuning subset (for selection) and the held-out test set (to
confirm the pick generalises) -- never picking a tau using the test numbers.

Usage:
    ../.venv/bin/python tune_200ms.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument_window as ev_mod  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402

WINDOW_MS = 200.0
FINE_TAU_GRID = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05,
                 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]


def legit_breakdown(per_file, rows_by_clip, pomdp_ns):
    n_total = n_before_ramp = n_legit = n_too_late = n_never = 0
    for s_idx, clips in per_file.items():
        for r in clips:
            n_total += 1
            idx = np.nonzero(r["actions"] != pomdp_ns.KEEP)[0]
            if len(idx) == 0:
                n_never += 1
                continue
            first_t = r["times"][idx[0]]
            row = rows_by_clip[r["clip"]]
            rs = float(row["ramp_start_s"])
            to = r["true_onset"]
            if first_t < rs:
                n_before_ramp += 1
            elif to is not None and first_t < to:
                n_legit += 1
            else:
                n_too_late += 1
    return n_total, n_before_ramp, n_legit, n_too_late, n_never


def main():
    hsi_root = Path(sys.argv[sys.argv.index("--hsi-root") + 1]) if "--hsi-root" in sys.argv \
        else Path("../Howling_Corrupted_SingleInstrument_HSI")
    cfg = FeatureWindow(WINDOW_MS)
    pomdp_ns = hsi_pomdp_window.build(cfg)
    P, Q, obs, rule_levels, rule_q = ev_mod.load_models(
        Path("transition_w200ms.npz"), Path("observation_w200ms.npz"), cfg, pomdp_ns)

    train = ev_mod.split_rows(hsi_root, "train")
    test = ev_mod.split_rows(hsi_root, "test")
    tune = train[::max(1, len(train) // ev_mod.N_TUNE)][:ev_mod.N_TUNE]
    rows_by_clip = {row["clip"]: row for row in gt.load_qc_report(hsi_root)}

    cands = {f"tau={t:g}": pomdp_ns.QMDPPolicy(Q, P, obs, tau=t) for t in FINE_TAU_GRID}
    print(f"tuning {len(cands)} tau values on {len(tune)} TRAIN clips ...")
    tuned = ev_mod.run_all(tune, hsi_root, cands, WINDOW_MS, keep_series=True)

    print(f"\n{'tau':>8s} {'howl%':>7s} {'reward':>9s} {'%before_ramp':>13s} "
          f"{'%legit':>8s} {'%too_late':>10s}   (TRAIN tuning subset)")
    train_rows = []
    for t in FINE_TAU_GRID:
        name = f"tau={t:g}"
        agg = ev_mod.summarise(tuned[name])
        n_total, n_before, n_legit, n_late, n_never = legit_breakdown(tuned[name], rows_by_clip,
                                                                       pomdp_ns)
        row = {"tau": t, "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
               "pct_before_ramp": 100 * n_before / n_total, "pct_legit": 100 * n_legit / n_total,
               "pct_too_late": 100 * n_late / n_total}
        train_rows.append(row)
        print(f"{t:8g} {100*row['howl_rate']:6.1f}% {row['reward']:9.1f} "
              f"{row['pct_before_ramp']:12.1f}% {row['pct_legit']:7.1f}% {row['pct_too_late']:9.1f}%")

    best_reward = max(train_rows, key=lambda r: r["reward"])
    best_legit = max(train_rows, key=lambda r: r["pct_legit"])
    # candidates worth checking on test: the pure reward-maximiser, the pure legit-maximiser,
    # and the best reward among taus with a "real" legit rate (>10%, not a degenerate policy)
    non_degenerate = [r for r in train_rows if r["pct_legit"] > 10]
    best_balanced = max(non_degenerate, key=lambda r: r["reward"]) if non_degenerate else best_reward
    picks = {"max_train_reward": best_reward["tau"], "max_train_legit": best_legit["tau"],
             "best_reward_with_legit>10%": best_balanced["tau"]}
    print(f"\ncandidate taus to confirm on TEST: {picks}")

    test_cands = {name: pomdp_ns.QMDPPolicy(Q, P, obs, tau=t) for name, t in picks.items()}
    test_results = ev_mod.run_all(test, hsi_root, test_cands, WINDOW_MS, keep_series=True)
    print(f"\n{'pick':28s} {'tau':>6s} {'howl%':>7s} {'reward':>9s} {'%before_ramp':>13s} "
          f"{'%legit':>8s} {'%too_late':>10s}   (HELD-OUT TEST)")
    for name, t in picks.items():
        agg = ev_mod.summarise(test_results[name])
        n_total, n_before, n_legit, n_late, n_never = legit_breakdown(test_results[name],
                                                                       rows_by_clip, pomdp_ns)
        print(f"{name:28s} {t:6g} {100*agg['howled_mean']:6.1f}% {agg['reward_mean']:9.1f} "
              f"{100*n_before/n_total:12.1f}% {100*n_legit/n_total:7.1f}% "
              f"{100*n_late/n_total:9.1f}%")


if __name__ == "__main__":
    main()

"""Fine-tau sweep + before-ramp/legit/too-late breakdown for the multi-input
stems POMDP, mirroring sweep_window_gaps.py as closely as possible. Reuses
already-built transition_hcs_f*_g*.npz / observation_hcs_f*_g*.npz models --
does not rebuild them.

Grouping for the breakdown is by BEAT, not by clip or by track: every clip
mixes a whole beat's tracks together (see hcs_ground_truth.py's docstring),
so beat is the correct "independent unit" here, same role source track
played for the single-instrument legit_breakdown_per_track.

Usage:
    ../.venv/bin/python sweep_stems_windows.py \
        --hcs-root ../Howling_Corrupted_Stems_HCS \
        --combos 100,25 150,25 175,25 --model-dir . --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_stems as ev  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
import hcs_pomdp as hp  # noqa: E402
from hsi_features_window import FEATURE_NAMES, FeatureWindow  # noqa: E402
from hsi_pomdp import KEEP, NeverCutPolicy  # noqa: E402
from tune_200ms import FINE_TAU_GRID  # noqa: E402


def legit_breakdown(per_file: dict) -> tuple[int, int, int, int, int]:
    n_total = n_before = n_legit = n_late = n_never = 0
    for beat, clips in per_file.items():
        for r in clips:
            n_total += 1
            idx = np.nonzero(r["actions"] != KEEP)[0]
            if len(idx) == 0:
                n_never += 1
                continue
            first_t, rs, to = r["times"][idx[0]], r["ramp_start_s"], r["true_onset"]
            if first_t < rs:
                n_before += 1
            elif to is not None and first_t < to:
                n_legit += 1
            else:
                n_late += 1
    return n_total, n_before, n_legit, n_late, n_never


def legit_breakdown_per_beat(per_file: dict) -> dict:
    frac_before, frac_legit, frac_late, frac_never = [], [], [], []
    for beat, clips in per_file.items():
        n = before = legit = late = never = 0
        for r in clips:
            n += 1
            idx = np.nonzero(r["actions"] != KEEP)[0]
            if len(idx) == 0:
                never += 1
                continue
            first_t, rs, to = r["times"][idx[0]], r["ramp_start_s"], r["true_onset"]
            if first_t < rs:
                before += 1
            elif to is not None and first_t < to:
                legit += 1
            else:
                late += 1
        if n == 0:
            continue
        frac_before.append(before / n)
        frac_legit.append(legit / n)
        frac_late.append(late / n)
        frac_never.append(never / n)
    nb = len(frac_before)
    return {"n_beats": nb,
            "pct_before_ramp": 100 * float(np.mean(frac_before)) if nb else float("nan"),
            "pct_legit": 100 * float(np.mean(frac_legit)) if nb else float("nan"),
            "pct_too_late": 100 * float(np.mean(frac_late)) if nb else float("nan"),
            "pct_never": 100 * float(np.mean(frac_never)) if nb else float("nan")}


def evaluate_combo(hcs_root: Path, window_ms: float, gap_ms: float, model_dir: Path,
                   jobs=None) -> dict:
    cfg = FeatureWindow(window_ms, window_ms + gap_ms)
    tag = f"f{window_ms:g}_g{gap_ms:g}"
    trans_path = model_dir / f"transition_hcs_{tag}.npz"
    obs_path = model_dir / f"observation_hcs_{tag}.npz"
    if not trans_path.exists() or not obs_path.exists():
        raise SystemExit(f"missing model files for {tag}: {trans_path}, {obs_path}")

    full_ev = ev.evaluate(hcs_root, trans_path, obs_path, window_ms, gap_ms, jobs=jobs)
    ns, P, Q, obs_model, rule_levels, rule_q = ev.load_models(trans_path, obs_path, cfg)
    beat_splits = gt.load_beat_splits(hcs_root)
    test = ev.split_rows(hcs_root, beat_splits, "test")

    cands = {f"tau={t:g}": hp.QMDPPolicy(Q, P, obs_model, tau=t) for t in FINE_TAU_GRID}
    fine_results = ev.run_all(test, hcs_root, cands, cfg, ns.DT_S, jobs=jobs)
    fine_rows = []
    for t in FINE_TAU_GRID:
        name = f"tau={t:g}"
        agg = ev.summarise(fine_results[name])
        n_total, n_before, n_legit, n_late, n_never = legit_breakdown(fine_results[name])
        weighted = legit_breakdown_per_beat(fine_results[name])
        fine_rows.append({"tau": t, "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
                          "pct_legit": weighted["pct_legit"],
                          "pct_before_ramp": weighted["pct_before_ramp"],
                          "pct_too_late": weighted["pct_too_late"]})
    best = max(fine_rows, key=lambda r: r["pct_legit"])

    table_by_name = {r["policy"]: r for r in full_ev["table"]}
    rule_weighted = legit_breakdown_per_beat(full_ev["results"]["rule"])
    return {
        "window_ms": window_ms, "gap_ms": gap_ms, "hop_ms": window_ms + gap_ms,
        "pomdp_chosen_tau": full_ev["tau"], "pomdp_chosen_howl": table_by_name["pomdp"]["howled_mean"],
        "pomdp_chosen_reward": table_by_name["pomdp"]["reward_mean"],
        "pomdp_best_tau": best["tau"], "pomdp_best_legit": best["pct_legit"],
        "pomdp_best_before_ramp": best["pct_before_ramp"], "pomdp_best_too_late": best["pct_too_late"],
        "pomdp_best_howl": best["howl_rate"], "pomdp_best_reward": best["reward"],
        "rule_legit": rule_weighted["pct_legit"], "rule_before_ramp": rule_weighted["pct_before_ramp"],
        "rule_too_late": rule_weighted["pct_too_late"],
        "rule_howl": table_by_name["rule"]["howled_mean"], "rule_reward": table_by_name["rule"]["reward_mean"],
        "never_cut_howl": table_by_name["never_cut"]["howled_mean"],
        "never_cut_reward": table_by_name["never_cut"]["reward_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--combos", nargs="+", required=True, help="window_ms,gap_ms pairs")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = args.out_dir / "stems_window_sweep.csv"
    fieldnames = ["window_ms", "gap_ms", "hop_ms", "pomdp_chosen_tau", "pomdp_chosen_howl",
                 "pomdp_chosen_reward", "pomdp_best_tau", "pomdp_best_legit",
                 "pomdp_best_before_ramp", "pomdp_best_too_late", "pomdp_best_howl",
                 "pomdp_best_reward", "rule_legit", "rule_before_ramp", "rule_too_late",
                 "rule_howl", "rule_reward", "never_cut_howl", "never_cut_reward"]
    with open(out_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for combo in args.combos:
        window_ms, gap_ms = (float(x) for x in combo.split(","))
        print(f"\n########## window={window_ms:g}ms gap={gap_ms:g}ms "
              f"(hop={window_ms+gap_ms:g}ms) ##########")
        row = evaluate_combo(args.hcs_root, window_ms, gap_ms, args.model_dir, jobs=args.jobs)
        with open(out_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        print(f"  chosen-tau={row['pomdp_chosen_tau']:g}: howl={100*row['pomdp_chosen_howl']:.1f}% "
              f"reward={row['pomdp_chosen_reward']:.1f}  |  best-tau={row['pomdp_best_tau']:g}: "
              f"legit={row['pomdp_best_legit']:.1f}% before={row['pomdp_best_before_ramp']:.1f}% "
              f"late={row['pomdp_best_too_late']:.1f}%  |  rule: legit={row['rule_legit']:.1f}% "
              f"before={row['rule_before_ramp']:.1f}% late={row['rule_too_late']:.1f}%")

    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()

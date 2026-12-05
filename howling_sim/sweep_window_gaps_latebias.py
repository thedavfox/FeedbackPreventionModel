"""Re-score the already-tuned (frame_ms, gap_ms) models from sweep_window_gaps.py,
picking tau by a selection rule that still wants high legit% but is willing to trade
a late action for a false alarm: an early (before-ramp) action is penalized far more
heavily than a late one.

Does NOT rebuild any transition/observation model -- it loads the .npz files already
built by sweep_window_gaps.py (transition_f{frame}_g{gap}.npz / observation_f..._g...npz)
so the existing models are untouched.

Selection rule per config:
    score(tau) = pct_legit - EARLY_PENALTY * pct_before_ramp - LATE_PENALTY * pct_too_late
EARLY_PENALTY >> LATE_PENALTY, so among taus with similar legit%, the one with fewer
false alarms (even if it racks up more "too late" misses) wins.

Usage:
    ../.venv/bin/python sweep_window_gaps_latebias.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --combos 175,25 175,50 150,25 150,50 125,25 125,50 100,25 100,50 \
        --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument_window as ev_mod  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402
from sweep_window_gaps import legit_breakdown  # noqa: E402
from tune_200ms import FINE_TAU_GRID  # noqa: E402

EARLY_PENALTY = 5.0   # cost per % of before-ramp (false-alarm) actions
LATE_PENALTY = 0.2    # cost per % of too-late actions -- much smaller on purpose


def evaluate_combo(hsi_root: Path, frame_ms: float, gap_ms: float, model_dir: Path,
                   rows_by_clip: dict, jobs=None):
    cfg = FeatureWindow(frame_ms, frame_ms + gap_ms)
    tag = f"f{frame_ms:g}_g{gap_ms:g}"
    trans_path = model_dir / f"transition_{tag}.npz"
    obs_path = model_dir / f"observation_{tag}.npz"
    if not trans_path.exists() or not obs_path.exists():
        raise SystemExit(f"missing model files for {tag}: {trans_path}, {obs_path} "
                         "(this script only reuses models built by sweep_window_gaps.py)")

    pomdp_ns = hsi_pomdp_window.build(cfg)
    P, Q, obs, rule_levels, rule_q = ev_mod.load_models(trans_path, obs_path, cfg, pomdp_ns)
    window_spec = (frame_ms, frame_ms + gap_ms)
    test = ev_mod.split_rows(hsi_root, "test")

    cands = {f"tau={t:g}": pomdp_ns.QMDPPolicy(Q, P, obs, tau=t) for t in FINE_TAU_GRID}
    fine_results = ev_mod.run_all(test, hsi_root, cands, window_spec, keep_series=True, jobs=jobs)

    fine_rows = []
    for t in FINE_TAU_GRID:
        name = f"tau={t:g}"
        agg = ev_mod.summarise(fine_results[name])
        n_total, n_before, n_legit, n_late, n_never = legit_breakdown(
            fine_results[name], rows_by_clip, pomdp_ns)
        pct_before = 100 * n_before / n_total
        pct_legit = 100 * n_legit / n_total
        pct_late = 100 * n_late / n_total
        pct_never = 100 * n_never / n_total
        score = pct_legit - EARLY_PENALTY * pct_before - LATE_PENALTY * pct_late
        fine_rows.append({
            "tau": t, "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
            "n_total": n_total, "n_before_ramp": n_before, "n_legit": n_legit,
            "n_too_late": n_late, "n_never": n_never,
            "pct_before_ramp": pct_before, "pct_legit": pct_legit,
            "pct_too_late": pct_late, "pct_never": pct_never, "score": score,
        })

    best = max(fine_rows, key=lambda r: r["score"])

    # rule baseline, same breakdown, for comparison
    ev = ev_mod.evaluate(hsi_root, trans_path, obs_path, window_spec, keep_series=True, jobs=jobs)
    table_by_name = {r["policy"]: r for r in ev["table"]}
    rn_total, rn_before, rn_legit, rn_late, rn_never = legit_breakdown(
        ev["results"]["rule"], rows_by_clip, pomdp_ns)

    return {
        "frame_ms": frame_ms, "gap_ms": gap_ms, "hop_ms": frame_ms + gap_ms,
        "pomdp_latebias_tau": best["tau"],
        "pomdp_latebias_howl": best["howl_rate"], "pomdp_latebias_reward": best["reward"],
        "pomdp_latebias_n": best["n_total"],
        "pomdp_latebias_n_before_ramp": best["n_before_ramp"],
        "pomdp_latebias_n_legit": best["n_legit"],
        "pomdp_latebias_n_too_late": best["n_too_late"],
        "pomdp_latebias_n_never": best["n_never"],
        "pomdp_latebias_pct_before_ramp": best["pct_before_ramp"],
        "pomdp_latebias_pct_legit": best["pct_legit"],
        "pomdp_latebias_pct_too_late": best["pct_too_late"],
        "rule_n": rn_total, "rule_n_before_ramp": rn_before, "rule_n_legit": rn_legit,
        "rule_n_too_late": rn_late, "rule_n_never": rn_never,
        "rule_pct_before_ramp": 100 * rn_before / rn_total,
        "rule_pct_legit": 100 * rn_legit / rn_total,
        "rule_pct_too_late": 100 * rn_late / rn_total,
        "rule_howl": table_by_name["rule"]["howled_mean"],
        "rule_reward": table_by_name["rule"]["reward_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--combos", nargs="+", required=True,
                    help="frame_ms,gap_ms pairs, e.g. 175,25 175,50")
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_clip = {row["clip"]: row for row in gt.load_qc_report(args.hsi_root)}
    out_csv = args.out_dir / "window_gap_sweep_latebias.csv"
    fieldnames = [
        "frame_ms", "gap_ms", "hop_ms",
        "pomdp_latebias_tau", "pomdp_latebias_howl", "pomdp_latebias_reward",
        "pomdp_latebias_n", "pomdp_latebias_n_before_ramp", "pomdp_latebias_n_legit",
        "pomdp_latebias_n_too_late", "pomdp_latebias_n_never",
        "pomdp_latebias_pct_before_ramp", "pomdp_latebias_pct_legit",
        "pomdp_latebias_pct_too_late",
        "rule_n", "rule_n_before_ramp", "rule_n_legit", "rule_n_too_late", "rule_n_never",
        "rule_pct_before_ramp", "rule_pct_legit", "rule_pct_too_late",
        "rule_howl", "rule_reward",
    ]
    with open(out_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    rows_out = []
    for combo in args.combos:
        frame_ms, gap_ms = (float(x) for x in combo.split(","))
        print(f"\n########## frame={frame_ms:g}ms gap={gap_ms:g}ms (hop={frame_ms+gap_ms:g}ms) ##########")
        row = evaluate_combo(args.hsi_root, frame_ms, gap_ms, args.model_dir, rows_by_clip,
                            jobs=args.jobs)
        rows_out.append(row)
        with open(out_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        print(f"  tau={row['pomdp_latebias_tau']:g}: legit={row['pomdp_latebias_pct_legit']:.1f}% "
              f"before_ramp={row['pomdp_latebias_pct_before_ramp']:.1f}% "
              f"too_late={row['pomdp_latebias_pct_too_late']:.1f}% "
              f"(n={row['pomdp_latebias_n_before_ramp']}/{row['pomdp_latebias_n_legit']}/"
              f"{row['pomdp_latebias_n_too_late']} of {row['pomdp_latebias_n']})  "
              f"howl={100*row['pomdp_latebias_howl']:.1f}% reward={row['pomdp_latebias_reward']:.1f}  |  "
              f"rule: legit={row['rule_pct_legit']:.1f}% before_ramp={row['rule_pct_before_ramp']:.1f}% "
              f"too_late={row['rule_pct_too_late']:.1f}%")

    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()

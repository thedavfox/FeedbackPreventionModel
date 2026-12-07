"""Evaluate/tune the multi-input stems POMDP, mirroring
evaluate_single_instrument_window.py as closely as possible: load the
already-built transition/observation models, tune tau (POMDP) and q (rule)
on a TRAIN subset, then score pomdp/rule/never_cut on the held-out TEST
beats.

Usage:
    ../.venv/bin/python evaluate_stems.py \
        --hcs-root ../Howling_Corrupted_Stems_HCS \
        --transition transition_hcs_f100_g25.npz \
        --observation observation_hcs_f100_g25.npz --window-ms 100 --gap-ms 25
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
import hcs_live  # noqa: E402
import hcs_pomdp as hp  # noqa: E402
from hsi_features_window import FEATURE_NAMES, FeatureWindow  # noqa: E402
from hsi_pomdp import KEEP, CUT, NeverCutPolicy  # noqa: E402

TAU_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
RULE_FEATURES = ["papr", "phpr", "pnpr", "ipmp"]
N_TUNE = 150


def load_models(transition: Path, observation: Path, cfg: FeatureWindow):
    trans = np.load(transition)
    if float(trans["hop_ms"]) != cfg.HOP_MS:
        raise SystemExit(f"transition model was not built on the {cfg.HOP_MS:g} ms clock")
    obs_npz = np.load(observation)
    if float(obs_npz["hop_ms"]) != cfg.HOP_MS:
        raise SystemExit(f"observation model was not built on the {cfg.HOP_MS:g} ms clock")
    ns = hp.build(cfg)
    P = ns.build_transition_models(trans["P"])
    obs_model = hp.MultiChannelNaiveBayesObs.load(observation)
    return ns, P, ns.value_iteration(P), obs_model, obs_npz["rule_levels"], obs_npz["rule_quantiles"]


def rule_thresholds(rule_quantiles: np.ndarray, i: int) -> dict:
    return {f: float(rule_quantiles[i, FEATURE_NAMES.index(f)]) for f in RULE_FEATURES}


def split_rows(hcs_root: Path, beat_splits: dict, split: str) -> list[dict]:
    return [r for r in gt.load_qc_report(hcs_root)
            if r["status"] == "ok" and gt.clip_split(r, beat_splits) == split]


def _run_clip(args):
    row, hcs_root, cfg_args, policies, dt = args
    cfg = FeatureWindow(*cfg_args)
    out = {}
    for name, pol in policies.items():
        out[name] = hcs_live.simulate_clip(hcs_root, row, cfg, pol, dt)
    return row["clip"], out


def run_all(rows, hcs_root: Path, policies: dict, cfg: FeatureWindow, dt: float,
           jobs: int | None = None) -> dict:
    results = {name: defaultdict(list) for name in policies}
    tasks = [(row, hcs_root, (cfg.FRAME_MS, cfg.HOP_MS), policies, dt) for row in rows]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, (clip, out) in enumerate(ex.map(_run_clip, tasks, chunksize=2), 1):
            for name, r in out.items():
                results[name][r["beat"]].append(r)
            print(f"  {i}/{len(rows)}", end="\r", flush=True)
    print()
    return results


def per_file_means(per_file: dict) -> dict:
    out = {m: [] for m in hcs_live.METRICS}
    for key in sorted(per_file):
        for m in hcs_live.METRICS:
            vals = [float(r[m]) for r in per_file[key] if r[m] is not None]
            out[m].append(np.mean(vals) if vals else np.nan)
    return {m: np.array(v) for m, v in out.items()}


def summarise(per_file: dict) -> dict:
    pf = per_file_means(per_file)
    row = {"n_groups": len(per_file), "n_clips": sum(len(v) for v in per_file.values())}
    for m in hcs_live.METRICS:
        ok = np.isfinite(pf[m])
        row[f"{m}_mean"] = float(pf[m][ok].mean()) if ok.any() else float("nan")
        row[f"{m}_std"] = float(pf[m][ok].std()) if ok.any() else float("nan")
    return row


def evaluate(hcs_root: Path, transition: Path, observation: Path, window_ms: float,
            gap_ms: float, jobs: int | None = None) -> dict:
    cfg = FeatureWindow(window_ms, window_ms + gap_ms)
    ns, P, Q, obs, rule_levels, rule_q = load_models(transition, observation, cfg)
    beat_splits = gt.load_beat_splits(hcs_root)
    train = split_rows(hcs_root, beat_splits, "train")
    test = split_rows(hcs_root, beat_splits, "test")
    if not test:
        raise SystemExit(f"no test 'ok' clips found under {hcs_root}")

    tune = train[::max(1, len(train) // N_TUNE)][:N_TUNE]
    cands = {f"pomdp tau={t:g}": hp.QMDPPolicy(Q, P, obs, tau=t) for t in TAU_GRID}
    cands.update({f"rule q={q:.2f}": hp.MultiChannelThresholdRulePolicy(
        rule_thresholds(rule_q, i), FEATURE_NAMES) for i, q in enumerate(rule_levels)})
    print(f"[{cfg}] tuning {len(cands)} candidates on {len(tune)} train clips ...")
    tuned = run_all(tune, hcs_root, cands, cfg, ns.DT_S, jobs=jobs)
    tuning = [dict(summarise(tuned[name]), policy=name,
                   family=name.split()[0], param=float(name.split("=")[1])) for name in cands]
    best = {fam: max((t for t in tuning if t["family"] == fam), key=lambda t: t["reward_mean"])
            for fam in ("pomdp", "rule")}
    tau = best["pomdp"]["param"]
    q_i = int(np.argmin(np.abs(rule_levels - best["rule"]["param"])))
    print(f"[{cfg}] chosen: tau = {tau:g}, rule q = {rule_levels[q_i]:.2f}")

    policies = {"pomdp": hp.QMDPPolicy(Q, P, obs, tau=tau),
                "rule": hp.MultiChannelThresholdRulePolicy(rule_thresholds(rule_q, q_i),
                                                           FEATURE_NAMES),
                "never_cut": NeverCutPolicy()}
    print(f"[{cfg}] running {len(policies)} policies on {len(test)} test clips ...")
    results = run_all(test, hcs_root, policies, cfg, ns.DT_S, jobs=jobs)
    table = [dict(summarise(results[name]), policy=name) for name in policies]
    return {"results": results, "table": table, "tuning": tuning, "tau": tau,
            "rule_q": float(rule_levels[q_i]), "cfg": cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--transition", type=Path, required=True)
    ap.add_argument("--observation", type=Path, required=True)
    ap.add_argument("--window-ms", type=float, required=True)
    ap.add_argument("--gap-ms", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()

    ev = evaluate(args.hcs_root, args.transition, args.observation, args.window_ms, args.gap_ms,
                 jobs=args.jobs)
    print(f"\n{'policy':12s} {'howl rate':>10s} {'lead_time':>10s} {'false_cuts':>11s} "
          f"{'gain_lost':>10s} {'reward':>10s}")
    for r in ev["table"]:
        print(f"{r['policy']:12s} {r['howled_mean']:10.3f} {r['lead_time_mean']:10.3f} "
              f"{r['false_cuts_mean']:11.2f} {r['gain_lost_db_mean']:10.2f} {r['reward_mean']:10.2f}")


if __name__ == "__main__":
    main()

"""Parameterised version of evaluate_single_instrument_w75.py: takes
--window-ms instead of being hardcoded to one size, tuning tau (POMDP) and
q (rule) fresh for that window's own transition/observation models -- a
window size is only a fair comparison if it gets its own tuning pass, not
the other sizes' chosen hyperparameters.

Note on multiprocessing: hsi_pomdp_window.build(cfg) returns closures
(step_reward/value_iteration defined inside build()), which standard
pickle can't send to worker processes. So _run_clip receives the plain
float window_ms and rebuilds cfg/pomdp_ns/LiveSim fresh inside each worker
instead of receiving a LiveSim object -- cheap (no I/O), and avoids the
pickling problem entirely. The policies themselves (QMDPPolicy etc.) are
plain data (numpy arrays + simple attributes) and pickle fine as-is.

Usage:
    ../.venv/bin/python evaluate_single_instrument_window.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --window-ms 75 \
        --transition transition_w75ms.npz --observation observation_w75ms.npz
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow, FEATURE_NAMES  # noqa: E402
from hsi_live_window import LiveSim  # noqa: E402

TAU_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
RULE_FEATURES = ["papr", "phpr", "pnpr", "ipmp"]
N_TUNE = 150
METRICS = ["howled", "lead_time", "false_cuts", "gain_lost_db", "reward"]
SCALARS = METRICS + ["n_cuts"]


def load_models(transition: Path, observation: Path, cfg: FeatureWindow, pomdp_ns):
    trans, obs_npz = np.load(transition), np.load(observation)
    for name, d in (("transition", trans), ("observation", obs_npz)):
        if "hop_ms" not in d or float(d["hop_ms"]) != cfg.HOP_MS:
            raise SystemExit(f"{name} model was not built on the {cfg.HOP_MS:g} ms decision "
                             f"clock; rebuild it with build_*_window.py --window-ms {cfg.HOP_MS:g}")
    if "log_probs" not in obs_npz:
        raise SystemExit("observation model is not the audio-only histogram model; rebuild it")
    if [str(x) for x in obs_npz["feature_names"]] != FEATURE_NAMES:
        raise SystemExit("observation model features differ from FEATURE_NAMES")
    P = pomdp_ns.build_transition_models(trans["P"])
    obs = pomdp_ns.NaiveBayesObs.load(observation)
    return P, pomdp_ns.value_iteration(P), obs, obs_npz["rule_levels"], obs_npz["rule_quantiles"]


def rule_thresholds(rule_quantiles: np.ndarray, i: int) -> dict:
    return {f: float(rule_quantiles[i, FEATURE_NAMES.index(f)]) for f in RULE_FEATURES}


def split_rows(hsi_root: Path, split: str):
    sources = gt.load_sources_full(hsi_root)
    out = []
    for row in gt.load_qc_report(hsi_root):
        src = sources[f"instr_{gt.source_index(row['clip']):03d}.wav"]
        if row["status"] == "ok" and src["split"] == split:
            out.append((row, src["original_file"]))
    return out


def _make_cfg(window_spec) -> FeatureWindow:
    """window_spec is either a single frame_ms (hop == frame, no gap/overlap)
    or a (frame_ms, hop_ms) pair (hop > frame: gap; hop < frame: overlap)."""
    return FeatureWindow(*window_spec) if isinstance(window_spec, tuple) else FeatureWindow(window_spec)


def _run_clip(args):
    (row, hsi_root, original_file, policies, thresholds_db, keep_series, keys, audio,
     window_spec) = args
    cfg = _make_cfg(window_spec)
    pomdp_ns = hsi_pomdp_window.build(cfg)
    sim = LiveSim(cfg, pomdp_ns)
    out = {}
    for name, pol in policies.items():
        r = (sim.simulate_closed_loop(row, hsi_root, original_file, pol, thresholds_db)
             if audio else sim.run_policy(row, hsi_root, original_file, pol, thresholds_db))
        r["clip"] = row["clip"]
        if not keep_series:
            r = {k: r[k] for k in (keys or SCALARS) + ["clip"]}
        else:
            r["y"] = None
        out[name] = r
    return row["clip"], out


def run_all(rows, hsi_root: Path, policies: dict, window_spec,
           thresholds_db=DEFAULT_THRESHOLDS_DB, keep_series: bool = False,
           jobs: int | None = None, keys=None, always_audio: bool = False) -> dict:
    results = {name: defaultdict(list) for name in policies}
    tasks = [(row, hsi_root, f, policies, thresholds_db, keep_series, keys, always_audio,
             window_spec) for row, f in rows]
    with ProcessPoolExecutor(max_workers=jobs or os.cpu_count()) as ex:
        for i, (clip, out) in enumerate(ex.map(_run_clip, tasks, chunksize=2), 1):
            for name, r in out.items():
                results[name][gt.source_index(clip)].append(r)
            print(f"  {i}/{len(rows)}", end="\r", flush=True)
    print()
    return results


def per_file_means(per_file: dict) -> dict:
    out = {m: [] for m in METRICS}
    for s_idx in sorted(per_file):
        for m in METRICS:
            vals = [float(r[m]) for r in per_file[s_idx] if r[m] is not None]
            out[m].append(np.mean(vals) if vals else np.nan)
    return {m: np.array(v) for m, v in out.items()}


def summarise(per_file: dict) -> dict:
    pf = per_file_means(per_file)
    row = {"n_files": len(per_file), "n_clips": sum(len(v) for v in per_file.values())}
    for m in METRICS:
        ok = np.isfinite(pf[m])
        row[f"{m}_mean"] = float(pf[m][ok].mean()) if ok.any() else float("nan")
        row[f"{m}_std"] = float(pf[m][ok].std()) if ok.any() else float("nan")
    return row


def print_table(table: list[dict], title: str):
    print(f"\n=== {title} ===")
    heads = ["howl rate", "lead time s", "false cuts", "gain lost dB", "reward"]
    print(f"{'policy':22s} " + " ".join(f"{h:>17s}" for h in heads))
    for r in table:
        cells = [f"{r[f'{m}_mean']:8.2f} +/-{r[f'{m}_std']:6.2f}" for m in METRICS]
        print(f"{r['policy']:22s} " + " ".join(f"{c:>17s}" for c in cells))


def evaluate(hsi_root: Path, transition: Path, observation: Path, window_spec,
            thresholds_db=DEFAULT_THRESHOLDS_DB, keep_series: bool = False,
            jobs: int | None = None) -> dict:
    cfg = _make_cfg(window_spec)
    pomdp_ns = hsi_pomdp_window.build(cfg)
    P, Q, obs, rule_levels, rule_q = load_models(transition, observation, cfg, pomdp_ns)
    train, test = split_rows(hsi_root, "train"), split_rows(hsi_root, "test")
    if not test:
        raise SystemExit(f"no test 'ok' clips found under {hsi_root}")

    tune = train[::max(1, len(train) // N_TUNE)][:N_TUNE]
    cands = {f"pomdp tau={t:g}": pomdp_ns.QMDPPolicy(Q, P, obs, tau=t) for t in TAU_GRID}
    cands.update({f"rule q={q:.2f}": pomdp_ns.ThresholdRulePolicy(rule_thresholds(rule_q, i))
                  for i, q in enumerate(rule_levels)})
    print(f"[{cfg}] tuning {len(cands)} candidates on {len(tune)} train clips ...")
    tuned = run_all(tune, hsi_root, cands, window_spec, thresholds_db, jobs=jobs)
    tuning = [dict(summarise(tuned[name]), policy=name,
                   family=name.split()[0], param=float(name.split("=")[1])) for name in cands]
    best = {fam: max((t for t in tuning if t["family"] == fam), key=lambda t: t["reward_mean"])
            for fam in ("pomdp", "rule")}
    tau = best["pomdp"]["param"]
    q_i = int(np.argmin(np.abs(rule_levels - best["rule"]["param"])))
    print(f"[{cfg}] chosen: tau = {tau:g}, rule q = {rule_levels[q_i]:.2f}")

    policies = {"pomdp": pomdp_ns.QMDPPolicy(Q, P, obs, tau=tau),
                "rule": pomdp_ns.ThresholdRulePolicy(rule_thresholds(rule_q, q_i)),
                "never_cut": pomdp_ns.NeverCutPolicy()}
    print(f"[{cfg}] running {len(policies)} policies on {len(test)} test clips ...")
    results = run_all(test, hsi_root, policies, window_spec, thresholds_db,
                      keep_series=keep_series, jobs=jobs)
    table = [dict(summarise(results[name]), policy=name) for name in policies]
    return {"results": results, "table": table, "tuning": tuning, "tau": tau,
            "rule_q": float(rule_levels[q_i]), "window_spec": window_spec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--window-ms", type=float, required=True)
    ap.add_argument("--transition", type=Path, required=True)
    ap.add_argument("--observation", type=Path, required=True)
    ap.add_argument("--thresholds-db", type=float, nargs=3, default=DEFAULT_THRESHOLDS_DB)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    ev = evaluate(args.hsi_root, args.transition, args.observation, args.window_ms,
                 tuple(args.thresholds_db), jobs=args.jobs)
    print_table(ev["table"], f"[{args.window_ms:g}ms] held-out test: mean +/- std of per-file means")


if __name__ == "__main__":
    main()

"""Sensitivity of the audible notch POMDP (docs/plan_audio_only.md, changes 2-4).

The first model (run_audible_experiment.py, audible_model.npz) learned notch
outcomes from a rule-driven explorer, which confounds "emerging" notches with
the worst howls; its Q prefers to wait in "emerging". Here:
1. Refit from paired runs: one notch at a random time vs the same clip with
   none, both scored over the next 0.5 s (several notch times per TRAIN
   clip). The observation model uses a separate random multi-notch run.
2. Sweep (tau, act_bias) on the same TRAIN subset, choose by audible reward.
3. Test on held-out TEST clips against the previous POMDP, the notch rule,
   the cut rule and never acting; also report how the sensitivity trades off
   and when the true howl frequency is first notched.

Usage:
    ../.venv/bin/python run_sensitivity_experiment.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --old-model audible_model.npz --rules observation_model_single.npz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import evaluate_single_instrument as ev
import hsi_audible as aud
import hsi_features as feat
import hsi_ground_truth as gt
import hsi_live as live
import hsi_notch as notch
import hsi_pomdp as pomdp
from run_audible_experiment import METRICS, print_table, summarise, write_csv

SEEDS = 4
RANDOM_PROB = 0.02
TAU_GRID = [0.05, 0.1, 0.2, 0.5, 1.0]
BIAS_GRID = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0]
RULE_NOTCH_Q, RULE_CUT_Q = 0.18, 0.30     # tuned in run_audible_experiment.py


def _explore_one(args):
    row, root, src, seed, prob = args
    n = len(feat.decision_ends(int(gt.CLIP_S * gt.FS)))
    pol = aud.RandomExplorePolicy(prob, seed=seed, n_steps=n)
    r = live.simulate_closed_loop(row, root, src, pol)
    return {"states": r["audible_states"], "actions": r["actions"], "obs": r["obs"],
            "loss": r["music_loss_t"]}


def hit_stats(results_never, results) -> dict:
    """When is the true howl frequency (QC'd msg_freq_hz) first notched,
    relative to the first audible howl after the ramp starts (never run)?"""
    delays, before, hit = [], 0, 0
    nev = {r["clip"]: r for rs in results_never.values() for r in rs}
    for rs in results.values():
        for r in rs:
            f_true = r["msg_freq_hz"]
            onset = next((i for i, s in enumerate(nev[r["clip"]]["audible_states"])
                          if s > 0 and i * pomdp.DT_S >= r["ramp_start_s"]), None)
            steps = np.flatnonzero(r["actions"] == pomdp.NOTCH)
            tol = max(notch.bandwidth_hz(f_true) / 2, feat.FS / feat.FRAME_N)
            ok = [i for i, f in zip(steps, r["notch_hz"]) if abs(f - f_true) <= tol]
            if onset is None:
                continue
            if ok:
                hit += 1
                delays.append((ok[0] - onset) * pomdp.DT_S)
                before += ok[0] <= onset
    n = sum(len(rs) for rs in results.values())
    return {"howl_notched_frac": hit / n, "notched_before_audible_frac": before / n,
            "median_delay_s": float(np.median(delays)) if delays else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--old-model", type=Path, default=Path("audible_model.npz"))
    ap.add_argument("--rules", type=Path, default=Path("observation_model_single.npz"))
    ap.add_argument("--model-out", type=Path, default=Path("audible_model_paired.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    np.set_printoptions(precision=4, suppress=True)
    train, test = ev.split_rows(args.hsi_root, "train"), ev.split_rows(args.hsi_root, "test")

    tasks = [(r, args.hsi_root, f, 1000 * k + i, p)
             for p, seeds in ((RANDOM_PROB, range(1)), (0.0, range(100, 100 + SEEDS)))
             for k in seeds for i, (r, f) in enumerate(train)]
    print(f"exploration: {len(tasks)} runs ...", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        logs = list(ex.map(_explore_one, tasks, chunksize=4))
    many, single = logs[:len(train)], logs[len(train):]
    nat = ev.run_all(train, args.hsi_root, {"never": pomdp.NeverCutPolicy()}, jobs=args.jobs,
                     keys=["audible_states"], always_audio=True)
    by_clip = {r["clip"]: r["audible_states"] for rs in nat["never"].values() for r in rs}
    natural = [{"states": by_clip[r["clip"]]} for r, _ in train]
    obs = pomdp.NaiveBayesObs.fit(
        [np.concatenate([l["obs"][l["states"] == s] for l in many]) for s in range(aud.N_AUD)],
        feat.FEATURE_NAMES)
    m = aud.fit_models(single, natural_logs=natural)            # belief dynamics, notch loss
    c = aud.paired_macro_counts(single, natural * SEEDS)
    norm = lambda x: (x + 1) / (x + 1).sum(axis=1, keepdims=True)  # noqa: E731
    g = pomdp.GAMMA
    notch_cost = aud.LOSS_COST_PER_DB_S * pomdp.DT_S * m["counts_notch_loss_db"] / (1 - g)
    Pk, Pn = norm(c["keep"]), norm(c["notch"])
    Q = aud.paired_macro_q(Pk, c["r_keep"], Pn, c["r_notch"] - notch_cost)
    obs.save(args.model_out, hop_ms=feat.HOP_MS, Q=Q, hold_steps=aud.HOLD_STEPS,
             P_keep=m["P_keep"], P_hold=m["P_hold"], P_keep_macro=Pk, P_notch_macro=Pn,
             R_keep_macro=c["r_keep"], R_notch_macro=c["r_notch"] - notch_cost, pairs=c["n"])
    print("paired notches per state", c["n"], "loss/notch", m["counts_notch_loss_db"],
          "cost", notch_cost)
    print("one-step P_keep^31\n", np.linalg.matrix_power(m["P_keep"], aud.HOLD_STEPS))
    print("paired keep\n", Pk, "\npaired notch\n", Pn, "\nR keep", c["r_keep"],
          "R notch", c["r_notch"] - notch_cost, "\nQ\n", Q,
          "\nQ(notch)-Q(keep):", Q[:, 1] - Q[:, 0], flush=True)

    tune = train[::max(1, len(train) // ev.N_TUNE)][:ev.N_TUNE]
    def mk(t, b):
        return aud.AudibleQMDPPolicy(Q, m["P_keep"], m["P_hold"], obs, tau=t, act_bias=b)

    cands = {f"tau {t:g} bias {b:g}": mk(t, b) for t in TAU_GRID for b in BIAS_GRID}
    tuned = ev.run_all(tune, args.hsi_root, cands, jobs=args.jobs, keys=METRICS, always_audio=True)
    tuning = [dict(summarise(tuned[n]), policy=n, param=n) for n in cands]
    print_table(tuning, "sensitivity sweep (train subset)")
    best = max(tuning, key=lambda t: t["reward_audible_mean"])["policy"]
    bt, bb = (float(x) for x in (best.split()[1], best.split()[3]))
    print("chosen:", best)

    old, oo = np.load(args.old_model), pomdp.NaiveBayesObs.load(args.old_model)
    rq = np.load(args.rules)
    th = lambda q: ev.rule_thresholds(rq["rule_quantiles"],  # noqa: E731
                                      int(np.argmin(np.abs(rq["rule_levels"] - q))))
    policies = {
        "never": pomdp.NeverCutPolicy(),
        "rule_cut": pomdp.ThresholdRulePolicy(th(RULE_CUT_Q), action=pomdp.CUT),
        "rule_notch": pomdp.ThresholdRulePolicy(th(RULE_NOTCH_Q), action=pomdp.NOTCH),
        "pomdp_old": aud.AudibleQMDPPolicy(old["Q"], old["P_keep"], old["P_hold"], oo, tau=0.5),
        "pomdp_new": mk(bt, bb),
    }
    for b in BIAS_GRID:                        # the operating curve, reported not chosen
        if b != bb:
            policies[f"pomdp_bias_{b:g}"] = mk(bt, b)
    res = ev.run_all(test, args.hsi_root, policies, jobs=args.jobs, keep_series=True,
                     always_audio=True)
    info = {r["clip"]: r for r, _ in test}
    for d in res.values():
        for rs in d.values():
            for r in rs:
                r["msg_freq_hz"] = float(info[r["clip"]]["msg_freq_hz"])
                r["ramp_start_s"] = float(info[r["clip"]]["ramp_start_s"])
    table = []
    for n in policies:
        row = dict(summarise(res[n]), policy=n, param=f"{bt:g}/{bb:g}" if n == "pomdp_new" else "")
        howl = np.mean([np.mean([float(aud.howl_cost(r["audible_states"]).sum()) for r in rs])
                        for rs in res[n].values()])
        row.update(howl_penalty=howl, music_penalty=row["reward_audible_mean"] - howl,
                   **hit_stats(res["never"], res[n]))
        table.append(row)
    print_table(table, "held-out test")
    for r in table:
        print(f"{r['policy']:16s} howl {r['howl_penalty']:8.1f} music {r['music_penalty']:7.1f}  "
              f"howl notched {r['howl_notched_frac']:.2f}  before audible "
              f"{r['notched_before_audible_frac']:.2f}  median delay {r['median_delay_s']:.2f} s")
    nc = {c["clip"]: c["reward_audible"] for rs in res["pomdp_new"].values() for c in rs}
    for other in ("rule_notch", "rule_cut", "pomdp_old"):
        oc = {c["clip"]: c["reward_audible"] for rs in res[other].values() for c in rs}
        d = [np.mean([nc[r["clip"]] - oc[r["clip"]] for r in rs]) for rs in res[other].values()]
        boot = np.random.default_rng(0).choice(d, (10_000, len(d))).mean(axis=1)
        print(f"pomdp_new better than {other} on", sum(nc[c] > oc[c] for c in nc), "of", len(nc),
              f" reward diff {np.mean(d):+.1f}, 95% CI over tracks "
              f"[{np.percentile(boot, 2.5):+.1f}, {np.percentile(boot, 97.5):+.1f}]")
    write_csv(args.out_dir / "sensitivity_test.csv", table)
    write_csv(args.out_dir / "sensitivity_tuning.csv", tuning)


if __name__ == "__main__":
    main()

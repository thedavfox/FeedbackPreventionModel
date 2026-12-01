"""Notch-filter action + audible howl states experiment
(docs/plan_audio_only.md, changes 1-4).

1. Explore: run ExplorePolicy (lenient threshold rule + random notches)
   through the closed-loop simulator on every TRAIN clip; also run every
   TRAIN clip with no intervention, for the natural (keep) dynamics.
2. Fit: P_keep, P_hold, P_macro, R_macro and the observation model from those
   runs (audio after notches included), save audible_model.npz.
3. Tune on a TRAIN subset, by audible reward: tau for the audible POMDP, and
   the threshold quantile for the notch rule and the broadband-cut rule.
4. Test on the held-out TEST clips: audible POMDP (notch), rule (notch),
   rule (4 dB cut), never act.
5. Save results/audible_*.csv and figures fig5-fig7.

Usage:
    ../.venv/bin/python run_audible_experiment.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --rules observation_model_single.npz --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_single_instrument as ev  # noqa: E402
import hsi_audible as aud  # noqa: E402
import hsi_features as feat  # noqa: E402
import hsi_live as live  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402

TAU_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
EXPLORE_RULE_LEVEL = 0.14     # lenient: fires often, so notches land in every state
EXPLORE_EPS = 0.01            # random notch probability per free step
METRICS = ["loud_s", "howl_s", "peak_rise_db", "n_actions", "false_actions",
           "music_loss_db", "reward_audible"]
LABELS = {"loud_s": "loud howl (s per clip)", "howl_s": "audible howl, emerging or loud (s)",
          "peak_rise_db": "peak howl rise (dB)", "n_actions": "actions per clip",
          "false_actions": "false actions per clip (no howl present)",
          "music_loss_db": "music loudness lost (dB)", "reward_audible": "reward per clip"}
COLORS = {"pomdp_notch": "tab:blue", "rule_notch": "tab:purple", "rule_cut": "tab:orange",
          "never": "tab:gray"}


# ------------------------------------------------------------------ explore
def _explore_one(args):
    row, root, src, thresholds = args
    pol = aud.ExplorePolicy(thresholds, EXPLORE_EPS, seed=zlib.crc32(row["clip"].encode()))
    r = live.simulate_closed_loop(row, root, src, pol)
    return {"states": r["audible_states"], "actions": r["actions"], "obs": r["obs"],
            "loss": r["music_loss_t"]}


def explore(train, root, thresholds, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        logs = []
        for i, log in enumerate(ex.map(_explore_one, [(r, root, f, thresholds) for r, f in train],
                                       chunksize=2), 1):
            logs.append(log)
            print(f"  explore {i}/{len(train)}", end="\r", flush=True)
    print()
    return logs


# ------------------------------------------------------------------ summaries
def summarise(per_file: dict) -> dict:
    row = {"n_files": len(per_file), "n_clips": sum(len(v) for v in per_file.values())}
    for m in METRICS:
        pf = np.array([np.mean([r[m] for r in per_file[s]]) for s in sorted(per_file)])
        row[f"{m}_mean"], row[f"{m}_std"] = float(pf.mean()), float(pf.std())
    return row


def print_table(rows, title):
    print(f"\n=== {title} ===")
    print(f"{'policy':20s}" + "".join(f"{m:>17s}" for m in METRICS))
    for r in rows:
        print(f"{r['policy']:20s}" + "".join(
            f"{r[f'{m}_mean']:9.2f}+/-{r[f'{m}_std']:5.2f}" for m in METRICS))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


# ------------------------------------------------------------------ figures
def plot_comparison(table, out):
    names = [r["policy"] for r in table]
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(8, 14), sharex=True)
    for ax, m in zip(axes, METRICS):
        vals = [r[f"{m}_mean"] for r in table]
        ax.bar(names, vals, yerr=[r[f"{m}_std"] for r in table], capsize=4,
               color=[COLORS[n] for n in names])
        for x, v in enumerate(vals):
            ax.annotate(f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}", (x, v),
                        textcoords="offset points", xytext=(14, 3), fontsize=8)
        ax.set_title(LABELS[m], fontsize=10)
        ax.axhline(0, color="black", linewidth=0.5)
        if m == "reward_audible":
            ax.set_yscale("symlog", linthresh=10)
    fig.suptitle("Held-out test files: notch vs broadband cut, audible-howl metrics\n"
                 "(mean +/- std across files)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_trajectory(never, pol, clip, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(never["times"], never["howl_rise_db"], color="tab:gray", label="no intervention")
    ax1.plot(pol["times"], pol["howl_rise_db"], color="tab:blue", label="POMDP with notches")
    t_end = pol["times"][-1]
    for th, lab in ((aud.EMERGING_DB, "emerging"), (aud.LOUD_DB, "loud")):
        ax1.axhline(th, color="red", linewidth=0.8, linestyle=":" if lab == "emerging" else "-")
        ax1.annotate(lab, (t_end, th), textcoords="offset points", xytext=(-2, 3), fontsize=8,
                     color="red", ha="right")
    nt = pol["times"][pol["actions"] == pomdp.NOTCH]
    y0 = ax1.get_ylim()[0]
    ax1.scatter(nt, np.full_like(nt, y0 + 2), marker="|", s=120, color="black", label="notch")
    last = -np.inf
    for f, t in zip(pol["notch_hz"], nt):
        if t - last >= 0.35:              # skip labels that would collide
            ax1.annotate(f"{f:.0f} Hz", (t, y0 + 4), fontsize=7, rotation=90)
            last = t
    ax1.set_ylabel("howl rise over clean source (dB)")
    ax1.set_title(f"{clip}: audible howl with and without the POMDP")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.plot(pol["times"], pol["belief_howling"], color="tab:red")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("belief P(loud)")
    ax2.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tuning(tuning, chosen, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    for fam in ("pomdp_notch", "rule_notch", "rule_cut"):
        pts = sorted((t for t in tuning if t["family"] == fam), key=lambda t: t["param"])
        ax.plot([t["false_actions_mean"] for t in pts], [t["loud_s_mean"] for t in pts], "o-",
                color=COLORS[fam], label=fam)
        for t in pts:
            ax.annotate(f"{t['param']:g}", (t["false_actions_mean"], t["loud_s_mean"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7, color=COLORS[fam])
        c = min(pts, key=lambda t: abs(t["param"] - chosen[fam]))
        ax.scatter([c["false_actions_mean"]], [c["loud_s_mean"]], s=180, facecolors="none",
                   edgecolors=COLORS[fam], linewidths=2)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("false actions per clip (symlog)")
    ax.set_ylabel("loud howl (s per clip)")
    ax.set_title("Tuning on training clips (ringed: best reward; lower-left is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--rules", type=Path, required=True,
                    help="observation_model_single.npz (rule threshold quantiles)")
    ap.add_argument("--model-out", type=Path, default=Path("audible_model.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rq = np.load(args.rules)
    levels, quant = rq["rule_levels"], rq["rule_quantiles"]
    explore_i = int(np.argmin(np.abs(levels - EXPLORE_RULE_LEVEL)))
    train, test = ev.split_rows(args.hsi_root, "train"), ev.split_rows(args.hsi_root, "test")

    print(f"exploring {len(train)} train clips ...")
    logs = explore(train, args.hsi_root, ev.rule_thresholds(quant, explore_i), args.jobs)
    print("no-intervention runs for the natural dynamics ...")
    nat = ev.run_all(train, args.hsi_root, {"never": pomdp.NeverCutPolicy()}, jobs=args.jobs,
                     keys=["audible_states"], always_audio=True)
    natural = [{"states": r["audible_states"]} for rs in nat["never"].values() for r in rs]
    m = aud.fit_models(logs, natural_logs=natural)
    obs_by_state = [np.concatenate([l["obs"][l["states"] == s] for l in logs])
                    for s in range(aud.N_AUD)]
    obs = pomdp.NaiveBayesObs.fit(obs_by_state, feat.FEATURE_NAMES)
    Q = aud.semi_mdp_q(m["P_keep"], m["P_macro"], m["R_keep"], m["R_macro"])
    obs.save(args.model_out, hop_ms=feat.HOP_MS, Q=Q, hold_steps=aud.HOLD_STEPS,
             **{k: v for k, v in m.items()})
    np.set_printoptions(precision=4, suppress=True)
    print("audible state counts:", [len(o) for o in obs_by_state])
    print("notch decisions per state:", m["counts_macro_n"],
          f" mean music loss per notch {m['counts_notch_loss_db']:.3f} dB")
    print("P_keep\n", m["P_keep"], "\nP_hold\n", m["P_hold"], "\nP_macro\n", m["P_macro"])
    print("R_keep", m["R_keep"], "R_macro", m["R_macro"], "\nQ\n", Q)

    tune = train[::max(1, len(train) // ev.N_TUNE)][:ev.N_TUNE]
    cands, meta = {}, {}
    for t in TAU_GRID:
        cands[f"pomdp_notch {t:g}"] = aud.AudibleQMDPPolicy(Q, m["P_keep"], m["P_hold"], obs, tau=t)
        meta[f"pomdp_notch {t:g}"] = ("pomdp_notch", t)
    for i, q in enumerate(levels):
        th = ev.rule_thresholds(quant, i)
        cands[f"rule_notch {q:.2f}"] = pomdp.ThresholdRulePolicy(th, action=pomdp.NOTCH)
        cands[f"rule_cut {q:.2f}"] = pomdp.ThresholdRulePolicy(th, action=pomdp.CUT)
        meta[f"rule_notch {q:.2f}"] = ("rule_notch", float(q))
        meta[f"rule_cut {q:.2f}"] = ("rule_cut", float(q))
    print(f"tuning {len(cands)} candidates on {len(tune)} train clips ...")
    tuned = ev.run_all(tune, args.hsi_root, cands, jobs=args.jobs, keys=METRICS, always_audio=True)
    tuning = [dict(summarise(tuned[n]), policy=n, family=meta[n][0], param=meta[n][1])
              for n in cands]
    best = {fam: max((t for t in tuning if t["family"] == fam), key=lambda t: t["reward_audible_mean"])
            for fam in COLORS if fam != "never"}
    print_table(sorted(tuning, key=lambda t: (t["family"], t["param"])), "tuning (train subset)")
    chosen = {fam: b["param"] for fam, b in best.items()}
    print("chosen:", chosen)

    qi = {fam: int(np.argmin(np.abs(levels - chosen[fam]))) for fam in ("rule_notch", "rule_cut")}
    policies = {
        "pomdp_notch": aud.AudibleQMDPPolicy(Q, m["P_keep"], m["P_hold"], obs, tau=chosen["pomdp_notch"]),
        "rule_notch": pomdp.ThresholdRulePolicy(ev.rule_thresholds(quant, qi["rule_notch"]),
                                                action=pomdp.NOTCH),
        "rule_cut": pomdp.ThresholdRulePolicy(ev.rule_thresholds(quant, qi["rule_cut"]),
                                              action=pomdp.CUT),
        "never": pomdp.NeverCutPolicy(),
    }
    print(f"testing {len(policies)} policies on {len(test)} test clips ...")
    res = ev.run_all(test, args.hsi_root, policies, jobs=args.jobs, keep_series=True,
                     always_audio=True)
    table = [dict(summarise(res[n]), policy=n, param=chosen.get(n, "")) for n in policies]
    print_table(table, "held-out test (mean +/- std of per-file means)")

    write_csv(args.out_dir / "audible_baselines.csv", table)
    write_csv(args.out_dir / "audible_tuning.csv", tuning)
    plot_comparison(table, args.out_dir / "fig5_audible_comparison.png")
    plot_tuning(tuning, chosen, args.out_dir / "fig7_audible_tuning.png")
    by = {n: {r["clip"]: r for rs in res[n].values() for r in rs} for n in policies}
    gain = {c: by["never"][c]["loud_s"] - by["pomdp_notch"][c]["loud_s"] for c in by["never"]}
    clip = max(gain, key=gain.get)
    plot_trajectory(by["never"][clip], by["pomdp_notch"][clip], clip,
                    args.out_dir / "fig6_audible_trajectory.png")
    print(f"figures saved (example clip {clip})")


if __name__ == "__main__":
    main()

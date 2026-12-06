"""Sweep (frame_ms, gap_ms) combinations: each decision still looks at the
most recent frame_ms of audio ending exactly at that decision instant, but
decisions happen frame_ms+gap_ms apart, so a gap_ms stretch of audio
between consecutive frames is never examined by either one. Compares
against gap=0 (the original "bigger windows, no overlap" experiment,
hsi_features_window.FeatureWindow(frame_ms)) to see whether the gap itself
helps, hurts, or does nothing -- see the conversation with David.

Tunes tau with the FINE grid (not the original coarse 8-value one) since
we found at window=200ms that low tau (0.001-0.003) matters a lot and a
coarse grid can miss it entirely.

Usage:
    ../.venv/bin/python sweep_window_gaps.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI \
        --combos 200,0 175,25 175,50 150,50 200,25 200,50 \
        --out-dir ../results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import build_observation_model_window as bom  # noqa: E402
import build_transition_matrix_window as btm  # noqa: E402
import evaluate_single_instrument_window as ev_mod  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_pomdp_window  # noqa: E402
from hsi_features_window import FeatureWindow  # noqa: E402
from tune_200ms import FINE_TAU_GRID  # noqa: E402

COLORS = {"pomdp": "tab:blue", "rule": "tab:purple"}


def build_models(hsi_root: Path, cfg: FeatureWindow, model_dir: Path):
    tag = f"f{cfg.FRAME_MS:g}_g{cfg.GAP_MS:g}"
    trans_path = model_dir / f"transition_{tag}.npz"
    obs_path = model_dir / f"observation_{tag}.npz"

    sources = btm.gt.load_sources(hsi_root)
    rows = [r for r in btm.gt.load_qc_report(hsi_root) if r["status"] == "ok"
            and btm.gt.clip_split(r, sources) == "train"]
    counts = btm.transition_counts(rows, cfg)
    smoothed = counts + 1
    P = smoothed / smoothed.sum(axis=1, keepdims=True)
    np.savez(trans_path, P=P, counts=counts, states=btm.STATE_NAMES, hop_ms=cfg.HOP_MS)

    k = len(bom.STATE_NAMES)
    buckets = [[] for _ in range(k)]
    sources2 = bom.gt.load_sources(hsi_root)
    for row in bom.gt.load_qc_report(hsi_root):
        if row["status"] != "ok" or bom.gt.clip_split(row, sources2) != "train":
            continue
        wav_path = hsi_root / "Music" / f"{row['clip']}.wav"
        if not wav_path.exists():
            continue
        obs = cfg.extract_features_for_clip(wav_path)
        states = bom.gt.decision_states(row, cfg)
        for s in range(k):
            buckets[s].append(obs[states == s])
    by_state = [np.concatenate(b, axis=0) for b in buckets]
    model = bom.pomdp_base.NaiveBayesObs.fit(by_state, bom.FEATURE_NAMES)
    rng = np.random.default_rng(0)
    samples = {f"sample_{bom.STATE_NAMES[s]}":
               by_state[s][rng.permutation(len(by_state[s]))[:bom.SAMPLE_PER_STATE]]
               for s in range(k)}
    model.save(obs_path, hop_ms=cfg.HOP_MS, counts=model.counts, states=bom.STATE_NAMES,
               rule_levels=bom.RULE_LEVELS,
               rule_quantiles=np.quantile(by_state[bom.pomdp_base.HOWLING], bom.RULE_LEVELS, axis=0),
               **samples)
    print(f"[{cfg}] models built -> {trans_path.name}, {obs_path.name}")
    return trans_path, obs_path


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


def legit_breakdown_per_track(per_file, rows_by_clip, pomdp_ns):
    """Same before-ramp/legit/too-late/never classification as legit_breakdown,
    but averaged WITHIN each source track first, then uniformly ACROSS tracks --
    same two-level averaging evaluate_single_instrument_window.summarise()
    already uses for reward/howl-rate. legit_breakdown's flat per-clip count
    silently weights tracks by how many renders they happened to get (24 each
    by construction for HSI, but post-QC "ok" counts differ per track, and the
    stems dataset's per-track counts vary a lot more -- 25 to 39). This is the
    statistically correct version: every track counts equally regardless of
    how many clips it contributed."""
    frac_before, frac_legit, frac_late, frac_never = [], [], [], []
    for s_idx, clips in per_file.items():
        n = before = legit = late = never = 0
        for r in clips:
            n += 1
            idx = np.nonzero(r["actions"] != pomdp_ns.KEEP)[0]
            if len(idx) == 0:
                never += 1
                continue
            first_t = r["times"][idx[0]]
            row = rows_by_clip[r["clip"]]
            rs = float(row["ramp_start_s"])
            to = r["true_onset"]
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
    n_tracks = len(frac_before)
    return {
        "n_tracks": n_tracks,
        "pct_before_ramp": 100 * float(np.mean(frac_before)) if n_tracks else float("nan"),
        "pct_legit": 100 * float(np.mean(frac_legit)) if n_tracks else float("nan"),
        "pct_too_late": 100 * float(np.mean(frac_late)) if n_tracks else float("nan"),
        "pct_never": 100 * float(np.mean(frac_never)) if n_tracks else float("nan"),
    }


def evaluate_combo(hsi_root: Path, frame_ms: float, gap_ms: float, model_dir: Path,
                   rows_by_clip: dict, jobs=None):
    cfg = FeatureWindow(frame_ms, frame_ms + gap_ms)
    trans_path, obs_path = build_models(hsi_root, cfg, model_dir)
    # evaluate() needs a window_spec: (frame_ms, hop_ms) if gap else a bare float
    window_spec = (frame_ms, frame_ms + gap_ms) if gap_ms else frame_ms
    ev = ev_mod.evaluate(hsi_root, trans_path, obs_path, window_spec, keep_series=True, jobs=jobs)
    # also sweep the fine tau grid directly for the pomdp policy to find its best point,
    # same methodology as tune_200ms_full_test.py (exploratory, not a clean held-out pick)
    pomdp_ns = hsi_pomdp_window.build(cfg)
    P, Q, obs, rule_levels, rule_q = ev_mod.load_models(trans_path, obs_path, cfg, pomdp_ns)
    test = ev_mod.split_rows(hsi_root, "test")
    cands = {f"tau={t:g}": pomdp_ns.QMDPPolicy(Q, P, obs, tau=t) for t in FINE_TAU_GRID}
    fine_results = ev_mod.run_all(test, hsi_root, cands, window_spec, keep_series=True, jobs=jobs)
    fine_rows = []
    for t in FINE_TAU_GRID:
        name = f"tau={t:g}"
        agg = ev_mod.summarise(fine_results[name])
        n_total, n_before, n_legit, n_late, _ = legit_breakdown(fine_results[name], rows_by_clip,
                                                                 pomdp_ns)
        fine_rows.append({"tau": t, "howl_rate": agg["howled_mean"], "reward": agg["reward_mean"],
                          "pct_legit": 100 * n_legit / n_total, "pct_before_ramp": 100 * n_before / n_total})
    best = max(fine_rows, key=lambda r: r["pct_legit"])
    table_by_name = {r["policy"]: r for r in ev["table"]}
    rule_legit = legit_breakdown(ev["results"]["rule"], rows_by_clip, pomdp_ns)
    return {
        "frame_ms": frame_ms, "gap_ms": gap_ms, "hop_ms": frame_ms + gap_ms,
        "pomdp_chosen_tau": ev["tau"], "pomdp_chosen_howl": table_by_name["pomdp"]["howled_mean"],
        "pomdp_chosen_reward": table_by_name["pomdp"]["reward_mean"],
        "pomdp_best_tau": best["tau"], "pomdp_best_legit": best["pct_legit"],
        "pomdp_best_howl": best["howl_rate"], "pomdp_best_reward": best["reward"],
        "rule_legit": 100 * rule_legit[2] / rule_legit[0],
        "rule_howl": table_by_name["rule"]["howled_mean"],
        "rule_reward": table_by_name["rule"]["reward_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--combos", nargs="+", required=True,
                    help="frame_ms,gap_ms pairs, e.g. 200,0 175,25 175,50")
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_clip = {row["clip"]: row for row in gt.load_qc_report(args.hsi_root)}
    out_csv = args.out_dir / "window_gap_sweep.csv"
    fieldnames = ["frame_ms", "gap_ms", "hop_ms", "pomdp_chosen_tau", "pomdp_chosen_howl",
                 "pomdp_chosen_reward", "pomdp_best_tau", "pomdp_best_legit", "pomdp_best_howl",
                 "pomdp_best_reward", "rule_legit", "rule_howl", "rule_reward"]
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
        print(f"  chosen-tau: howl={100*row['pomdp_chosen_howl']:.1f}% reward={row['pomdp_chosen_reward']:.1f}  |  "
              f"best-tau={row['pomdp_best_tau']:g}: legit={row['pomdp_best_legit']:.1f}% "
              f"howl={100*row['pomdp_best_howl']:.1f}%  |  rule: legit={row['rule_legit']:.1f}% "
              f"howl={100*row['rule_howl']:.1f}%")

    print(f"\n{'frame':>6s} {'gap':>5s} {'pomdp_best_legit%':>18s} {'pomdp_best_howl%':>17s} "
          f"{'rule_legit%':>12s} {'rule_howl%':>11s}")
    for r in rows_out:
        print(f"{r['frame_ms']:6g} {r['gap_ms']:5g} {r['pomdp_best_legit']:18.1f} "
              f"{100*r['pomdp_best_howl']:17.1f} {r['rule_legit']:12.1f} {100*r['rule_howl']:11.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = [f"f{r['frame_ms']:g}/g{r['gap_ms']:g}" for r in rows_out]
    x = np.arange(len(rows_out))
    axes[0].bar(x, [r["pomdp_best_legit"] for r in rows_out], color="tab:blue")
    axes[0].set_title("POMDP: best legit%% found across tau", fontsize=9)
    axes[1].bar(x, [100 * r["pomdp_best_howl"] for r in rows_out], color="tab:red")
    axes[1].set_title("POMDP: howl%% at that same best-legit tau", fontsize=9)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    fig.suptitle("Effect of a gap between analysis frames (frame_ms/gap_ms)")
    fig.tight_layout()
    out_png = args.out_dir / "window_gap_sweep.png"
    fig.savefig(out_png, dpi=150)
    print(f"\nsaved {out_csv}")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()

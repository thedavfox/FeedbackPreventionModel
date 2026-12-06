"""Run the policies on complete songs that were never used for training.

Each song (full mix, 16 kHz mono) goes through a NEW room (synthetic AIR from
a seed the datasets never use). Two fader profiles:
  push       START_BELOW_DB under the room's limit (MSG) until PUSH_S, then
             pushed to OVER_DB above it and left there to the end;
  startstop  feedback starts and stops: repeated episodes over the limit
             (random overshoot, hold and gap), back to START_BELOW_DB between.
Writes mic and speaker wavs per policy (one shared volume per song and
signal) plus metrics.csv.

Usage:
    ../.venv/bin/python run_full_songs.py --songs <folder with */mp3/*.mp3> \
        --profile startstop --out ../listening_start_stop
"""
from __future__ import annotations

import argparse
import csv
import glob
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import evaluate_single_instrument as ev
import howling_sim as hs
import hsi_audible as aud
import hsi_features as feat
import hsi_live as live
import hsi_pomdp as pomdp
from generate_dataset import decode_to_16k_mono

FS = hs.FS
SEED = 2026
START_BELOW_DB, OVER_DB, PUSH_S, PUSH_LEN_S = 6.0, 1.5, 30.0, 2.0
MIN_S, MAX_S = 90.0, 240.0
STEM_LENGTHS_S = (150.857, 142.004, 122.888, 170.667, 45.739, 50.110, 62.0, 227.556)
NAMES = {"never": "1_never", "rule_cut": "2_rule_cut", "rule_notch": "3_rule_notch",
         "pomdp": "4_pomdp"}
FIRST_S, RAMP_S = 15.0, 2.0                                  # startstop profile
HOLD_RANGE_S, GAP_RANGE_S, OVER_RANGE_DB = (6.0, 15.0), (12.0, 25.0), (0.5, 3.0)


def start_stop_profile(n: int, msg_db: float, rng):
    """Gain (dB) and [(limit crossed up s, limit crossed down s, overshoot dB)]."""
    lo = msg_db - START_BELOW_DB
    pts_t, pts_g, eps, t = [0.0], [lo], [], FIRST_S
    total = n / FS
    while True:
        hold, over = rng.uniform(*HOLD_RANGE_S), rng.uniform(*OVER_RANGE_DB)
        end = t + RAMP_S + hold + RAMP_S
        if end + 8.0 > total:
            break
        pts_t += [t, t + RAMP_S, t + RAMP_S + hold, end]
        pts_g += [lo, msg_db + over, msg_db + over, lo]
        frac = START_BELOW_DB / (START_BELOW_DB + over)
        eps.append((t + RAMP_S * frac, end - RAMP_S * frac, over))
        t = end + rng.uniform(*GAP_RANGE_S)
    return np.interp(np.arange(n) / FS, pts_t, pts_g), eps


def pick_songs(root: Path, n: int) -> list[tuple[str, np.ndarray]]:
    """Seeded random songs of MIN_S..MAX_S, skipping any whose length matches
    an exported training stem (it could be the same beat)."""
    paths = sorted(glob.glob(str(root / "*" / "mp3" / "*.mp3")))
    order = np.random.default_rng(SEED).permutation(len(paths))
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in order:
            x = decode_to_16k_mono(paths[i], tmp)
            dur = len(x) / FS
            if not MIN_S <= dur <= MAX_S or min(abs(dur - s) for s in STEM_LENGTHS_S) < 1.0:
                continue
            out.append((paths[i], x))
            if len(out) == n:
                break
    return out


def run_song(args):
    k, path, x, policies, out_root, profile, wavs = args
    rng = np.random.default_rng([SEED, k])
    delay = int(round(rng.uniform(20e-3, 30e-3) * FS))
    msg = float(rng.uniform(6.0, 14.0))
    F, info = hs.normalise_air_to_msg(hs.make_synthetic_air(rng), delay, FS, msg)
    _, v = hs.prepare_source(x, rng)
    if profile == "push":
        base = hs.gain_profile_db(len(v), FS, msg - START_BELOW_DB, msg + OVER_DB, PUSH_S,
                                  PUSH_LEN_S)
        cross = PUSH_S + PUSH_LEN_S * START_BELOW_DB / (START_BELOW_DB + OVER_DB)
        eps = [(cross, len(v) / FS, OVER_DB)]
    else:
        base, eps = start_stop_profile(len(v), msg, np.random.default_rng([SEED, k, 7]))
    t_dec = feat.decision_ends(len(v)) / FS
    on = np.zeros(len(t_dec), bool)
    for a, b, _ in eps:
        on |= (t_dec >= a) & (t_dec < b)
    after = t_dec >= eps[0][0]
    mic, spk, rows = {}, {}, []
    for p, pol in policies.items():
        out, rec = live.run_loop(v, F, base, delay, pol)
        r = live.audible_score(out.y, v, rec)
        howl = float(aud.howl_cost(r["audible_states"]).sum())
        mic[p], spk[p] = out.y, out.u
        mins = len(v) / FS / 60
        act = rec["actions"] != pomdp.KEEP
        st, loss = r["audible_states"], r["music_loss_t"]
        # delay from crossing the limit to the first action, episodes with one
        delays = [next((x - a for x in t_dec[act] if a <= x < b), None) for a, b, _ in eps]
        hits = [x for x in delays if x is not None]
        rows.append({"song": f"song{k + 1}", "minutes": round(mins, 2), "policy": p,
                     "episodes": len(eps), "on_s": round(float(on.sum() * pomdp.DT_S), 1),
                     "loud_s": round(r["loud_s"], 1), "audible_s": round(r["howl_s"], 1),
                     "audible_when_off_s": round(float(pomdp.DT_S * np.sum((st > 0) & ~on)), 1),
                     "n_actions": r["n_actions"], "false_actions": r["false_actions"],
                     "actions_when_off": int(np.sum(act & ~on)),
                     "episodes_with_action": len(hits),
                     "mean_delay_s": round(float(np.mean(hits)), 2) if hits else "",
                     "music_lost_off_db": round(float(loss[~on & after].mean()), 2)
                     if np.any(~on & after) else "",
                     "music_lost_end_db": round(r["music_loss_db"], 2),
                     "howl_penalty_per_min": round(howl / mins, 1),
                     "music_penalty_per_min": round((r["reward_audible"] - howl) / mins, 1),
                     "reward_per_min": round(r["reward_audible"] / mins, 1),
                     "howl_freq_hz": round(info.freq_hz, 1),
                     "episode_times_s": " ".join(f"{a:.0f}-{b:.0f}(+{o:.1f}dB)" for a, b, o in eps),
                     "notch_hz": " ".join(f"{f:.0f}" for f in rec["notch_hz"])})
    if not wavs:
        return rows
    d = out_root / f"song{k + 1}"
    d.mkdir(parents=True, exist_ok=True)
    gm = 0.7 / max(np.abs(v).max(), max(np.abs(y).max() for y in mic.values()))
    gs = 0.7 / max(np.abs(u).max() for u in spk.values())
    save = lambda n, s: wavfile.write(d / n, FS, np.round(s * 32767).astype(np.int16))  # noqa: E731
    save("mic_0_clean_source.wav", v * gm)
    for p in policies:
        save(f"mic_{NAMES[p]}.wav", mic[p] * gm)
        save(f"speaker_{NAMES[p]}.wav", spk[p] * gs)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=Path, required=True)
    ap.add_argument("--profile", choices=("push", "startstop"), default="startstop")
    ap.add_argument("--model", type=Path, default=Path("audible_model_paired.npz"))
    ap.add_argument("--tau", type=float, default=0.1, help="chosen on training clips")
    ap.add_argument("--bias", type=float, default=-1.0, help="chosen on training clips")
    ap.add_argument("--rules", type=Path, default=Path("observation_model_single.npz"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--no-wav", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m, obs = np.load(args.model), pomdp.NaiveBayesObs.load(args.model)
    rq = np.load(args.rules)
    th = lambda q: ev.rule_thresholds(rq["rule_quantiles"],  # noqa: E731
                                      int(np.argmin(np.abs(rq["rule_levels"] - q))))
    policies = {"never": pomdp.NeverCutPolicy(),
                "rule_cut": pomdp.ThresholdRulePolicy(th(0.30), action=pomdp.CUT),
                "rule_notch": pomdp.ThresholdRulePolicy(th(0.18), action=pomdp.NOTCH),
                "pomdp": aud.AudibleQMDPPolicy(m["Q"], m["P_keep"], m["P_hold"], obs,
                                               tau=args.tau, act_bias=args.bias)}
    songs = pick_songs(args.songs.expanduser(), args.n)
    for p, x in songs:
        print(Path(p).relative_to(args.songs.expanduser()), f"{len(x) / FS:.0f} s")
    with ProcessPoolExecutor() as ex:
        rows = sum(ex.map(run_song, [(k, p, x, policies, args.out, args.profile, not args.no_wav)
                                     for k, (p, x) in enumerate(songs)]), [])
    with open(args.out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keys = ["loud_s", "audible_s", "audible_when_off_s", "n_actions", "false_actions",
            "actions_when_off", "music_lost_off_db", "music_lost_end_db",
            "howl_penalty_per_min", "music_penalty_per_min", "reward_per_min"]
    for r in rows:
        print(r["song"][:22].ljust(22), r["policy"].ljust(16), *(str(r[k]).rjust(8) for k in keys))
    print("MEAN  ", keys)
    for p in policies:
        rs = [r for r in rows if r["policy"] == p]
        print(p.ljust(16), *(f"{np.mean([r[k] for r in rs if r[k] != ''] or [np.nan]):9.2f}"
                             for k in keys))


if __name__ == "__main__":
    main()

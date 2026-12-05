"""Parameterised version of hsi_live_w75.py: LiveSim(cfg) wraps one
FeatureWindow config (any size) instead of hardcoding 75ms, so a whole
range of window sizes can be swept (see sweep_window_sizes.py) without a
new hardcoded hsi_live_<N>ms.py per size.

Same physical-vs-decision-clock decoupling as hsi_live_w75.py: howling_sim.
simulate_loop's block size must stay <= every clip's mixer delay (20-30ms,
320-480 samples), so for window sizes bigger than that, the loop is still
physically stepped in small safe blocks while the policy only decides once
per window. physical_block_n() picks the largest divisor of HOP_N that's
<= MIN_DELAY_N=320 (the global minimum over DELAY_MS_RANGE), so one fixed
block size is safe for every clip regardless of its own randomised delay.
For window sizes already <= 320 samples (<=20ms), block == HOP_N exactly,
same as the original hsi_live.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import sosfilt

sys.path.insert(0, str(Path(__file__).parent))
import howling_sim as hs  # noqa: E402
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB, to_states  # noqa: E402
from generate_single_instrument_dataset import CLIP_S, SEED  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_features as feat_orig  # noqa: E402 -- only to align to the audible score's clock
import hsi_pomdp as pomdp_orig  # noqa: E402 -- only for the audible score's original-clock dt
import hsi_audible as aud  # noqa: E402
import hsi_notch as notch  # noqa: E402
from hsi_features_window import FeatureWindow

FS = hs.FS
HOWLING = STATE_NAMES.index("howling")
MIN_DELAY_N = 320   # samples; global minimum over generate_single_instrument_dataset.DELAY_MS_RANGE


def physical_block_n(frame_n: int, hop_n: int, min_delay_n: int = MIN_DELAY_N) -> int:
    """Largest divisor of gcd(frame_n, hop_n) that is <= min_delay_n.

    Decision points are at FRAME_N, FRAME_N+HOP_N, FRAME_N+2*HOP_N, ... .
    Block-stepping from 0 only ever lands exactly on all of them if the
    block size divides BOTH frame_n (so it hits the first one) and hop_n
    (so it keeps hitting every one after). When frame_n == hop_n (no gap)
    this reduces to dividing hop_n alone, same as before; for a gap
    (frame_n != hop_n) dividing hop_n alone isn't enough -- e.g. frame=175ms
    (2800 samples), hop=200ms (3200 samples): 320 divides 3200 but not
    2800, so block-stepping by 320 from 0 skips straight over sample 2800
    and the first decision never fires. Found this the hard way."""
    g = np.gcd(frame_n, hop_n)
    if g <= min_delay_n:
        return int(g)
    for b in range(min_delay_n, 0, -1):
        if g % b == 0:
            return b
    return 1   # unreachable: b=1 always divides


def load_mono_16k(path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == FS, f"{path}: expected {FS} Hz, got {sr}"
    return x.astype(float)


def reconstruct_clean_segment(row: dict, original_file: str) -> np.ndarray:
    x = load_mono_16k(original_file)
    start = int(round(float(row["crop_start_s"]) * FS))
    n = int(round(CLIP_S * FS))
    return x[start:start + n]


def reconstruct_v(row: dict, original_file: str, s_idx: int, a_idx: int, c_idx: int,
                  seed: int = SEED) -> np.ndarray:
    seg = reconstruct_clean_segment(row, original_file)
    noise_rng = np.random.default_rng([seed, s_idx, a_idx, c_idx, 1])
    _, v = hs.prepare_source(seg, noise_rng)
    return v


def load_raw_air(hsi_root: Path, a_idx: int) -> np.ndarray:
    sr, F = wavfile.read(hsi_root / "AIRs" / f"AIR_{a_idx:03d}.wav")
    assert sr == FS
    return F.astype(float)


def _clip_setup(row: dict):
    s_idx = gt.source_index(row["clip"])
    a_idx = int(row["clip"][10:13])
    c_idx = int(row["clip"][13:15])
    delay_samples = max(1, int(round(float(row["delay_ms"]) / 1000 * FS)))
    base_gain_db = gt.gain_curve(row)
    return s_idx, a_idx, c_idx, delay_samples, float(row["msg_db"]), base_gain_db


class LiveSim:
    """All the closed-loop simulation/scoring logic, bound to one
    (FeatureWindow, pomdp namespace) pair. Mirrors hsi_live.py's module-
    level functions as methods."""

    def __init__(self, cfg: FeatureWindow, pomdp_ns):
        self.cfg = cfg
        self.pomdp = pomdp_ns
        self.physical_block_n = physical_block_n(cfg.FRAME_N, cfg.HOP_N)

    def _score(self, row, ends, actions, cum_before, base_gain_db, msg_db, thresholds_db) -> dict:
        pomdp = self.pomdp
        n = len(base_gain_db)
        idx = np.minimum(ends, n - 1)
        step = np.where(actions == pomdp.CUT, pomdp.CUT_STEP_DB, 0.0)
        cum_after = cum_before + step
        state_before = to_states(msg_db - (base_gain_db[idx] - cum_before), thresholds_db)
        dt = pomdp.DT_S
        reward = float(-pomdp.HOWL_PENALTY_PER_S * dt * np.sum(state_before == HOWLING)
                       - pomdp.CUT_COST_PER_DB_S * dt * np.sum(cum_after))

        cut_per_sample = np.zeros(n)
        for e, c in zip(ends, step):
            if c:
                cut_per_sample[min(e, n):] += c
        realised_margin_full = msg_db - (base_gain_db - cut_per_sample)
        howled = bool(np.any(to_states(realised_margin_full, thresholds_db) == HOWLING))

        true_onset = gt.onset_time_s(row, thresholds_db)
        cut_idx = np.nonzero(actions == pomdp.CUT)[0]
        first_cut_time = float(ends[cut_idx[0]] / FS) if len(cut_idx) else None
        lead_time = (true_onset - first_cut_time) if (true_onset is not None and
                                                       first_cut_time is not None) else None
        return {"howled": howled, "lead_time": lead_time,
                "gain_lost_db": float(cum_after[-1]) if len(cum_after) else 0.0,
                "n_cuts": int(len(cut_idx)),
                "false_cuts": int(np.sum((actions == pomdp.CUT) & (state_before == pomdp.STABLE))),
                "reward": reward, "times": ends / FS,
                "actions": actions, "true_onset": true_onset,
                "true_margin_db": gt.margin_curve(row)[idx],
                "realised_margin_db": realised_margin_full[idx]}

    def _music_loss_db(self, v, sos, cut_db) -> float:
        v_out = sosfilt(sos, v) if len(sos) else v
        v_out = v_out * 10 ** (-cut_db / 20)
        return float(10 * np.log10(np.sum(v ** 2) / max(np.sum(v_out ** 2), 1e-30)))

    def _audible_score(self, y, v, actions, ends, configs) -> dict:
        pomdp = self.pomdp
        rise = aud.howl_rise(y, v)
        st = aud.to_audible_states(rise)
        dt = pomdp_orig.DT_S
        orig_ends = feat_orig.decision_ends(len(y))
        idx_map = np.clip(np.searchsorted(orig_ends, ends) - 1, 0, len(st) - 1)
        loss_t = np.zeros(len(actions))
        for step, sos, cut_db in configs:
            loss_t[step:] = self._music_loss_db(v, sos, cut_db)
        reward = float(aud.howl_cost(st).sum() - aud.LOSS_COST_PER_DB_S * dt * loss_t.sum())
        return {"howl_rise_db": rise, "audible_states": st, "music_loss_t": loss_t,
                "music_loss_db": float(loss_t[-1]) if len(loss_t) else 0.0,
                "howl_s": float(dt * np.sum(st >= aud.EMERGING)),
                "loud_s": float(dt * np.sum(st == aud.LOUD)),
                "peak_rise_db": float(rise.max()),
                "n_actions": int(np.sum(actions != pomdp.KEEP)),
                "false_actions": int(np.sum((actions != pomdp.KEEP) & (st[idx_map] == aud.NONE))),
                "reward_audible": reward}

    def simulate_closed_loop(self, row: dict, hsi_root: Path, original_file: str, policy,
                             thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
        cfg, pomdp = self.cfg, self.pomdp
        s_idx, a_idx, c_idx, delay_samples, msg_db, base_gain_db = _clip_setup(row)
        if self.physical_block_n > delay_samples:
            raise ValueError(f"physical block {self.physical_block_n} > mixer delay "
                             f"{delay_samples} samples (clip {row['clip']})")
        F, _ = hs.normalise_air_to_msg(load_raw_air(hsi_root, a_idx), delay_samples, FS, msg_db)
        v = reconstruct_v(row, original_file, s_idx, a_idx, c_idx)
        n = len(v)
        g = hs.db2lin(base_gain_db)
        ends = cfg.decision_ends(n)
        is_decision = set(ends.tolist())

        policy.reset()
        extractor = cfg.extractor()
        bank = notch.NotchBank()
        rec = {"actions": [], "cum_before": [], "obs": [], "belief_howling": [], "configs": []}
        cum = [0.0]

        def on_block(e, y_so_far, g_arr):
            if e not in is_decision:
                return
            obs = extractor.step(y_so_far, e)
            action = policy.decide(e / FS, obs)
            rec["actions"].append(action)
            rec["cum_before"].append(cum[0])
            rec["obs"].append(obs)
            belief = getattr(policy, "belief", None)
            rec["belief_howling"].append(belief[-1] if belief is not None else np.nan)
            if action == pomdp.CUT:
                cum[0] += pomdp.CUT_STEP_DB
                g_arr[e:] = hs.db2lin(base_gain_db[e:] - cum[0])
            if action != pomdp.KEEP:
                rec["configs"].append((len(rec["actions"]) - 1, bank.sos().copy(), cum[0]))

        out = hs.simulate_loop(v, F, g, delay_samples, clip=1.0, on_block=on_block,
                               block=self.physical_block_n, filt=bank)
        res = self._score(row, ends, np.array(rec["actions"], int), np.array(rec["cum_before"]),
                          base_gain_db, msg_db, thresholds_db)
        res.update(y=out.y, obs=np.array(rec["obs"]), belief_howling=np.array(rec["belief_howling"]))
        res.update(self._audible_score(out.y, v, res["actions"], ends, rec["configs"]))
        return res

    def simulate_no_audio(self, row: dict, policy, thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
        pomdp, cfg = self.pomdp, self.cfg
        if getattr(policy, "needs_audio", True):
            raise ValueError("simulate_no_audio needs a policy that ignores observations")
        _, _, _, _, msg_db, base_gain_db = _clip_setup(row)
        ends = cfg.decision_ends(len(base_gain_db))
        policy.reset()
        actions, cum_before = [], []
        cum = 0.0
        for e in ends:
            a = policy.decide(e / FS, None)
            actions.append(a)
            cum_before.append(cum)
            if a == pomdp.CUT:
                cum += pomdp.CUT_STEP_DB
        res = self._score(row, ends, np.array(actions, int), np.array(cum_before),
                          base_gain_db, msg_db, thresholds_db)
        res.update(y=None, obs=None, belief_howling=np.full(len(ends), np.nan))
        return res

    def run_policy(self, row: dict, hsi_root: Path, original_file: str, policy,
                  thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
        if getattr(policy, "needs_audio", True):
            return self.simulate_closed_loop(row, hsi_root, original_file, policy, thresholds_db)
        return self.simulate_no_audio(row, policy, thresholds_db)

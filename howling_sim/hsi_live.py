"""Truly closed-loop evaluation: the policy's gain cuts are applied to the
REAL simulated loop as it runs, so every later observation actually reflects
earlier actions. This replaces the open-loop approximation in
evaluate_single_instrument.py (where actions were scored against a fixed,
pre-rendered recording and could never change what the agent "heard").

How: howling_sim.simulate_loop processes the loop in short causal blocks
(here hsi_features.HOP_N samples, the POMDP decision clock, which is shorter
than every mixer delay so the simulation stays exact) and takes an on_block
hook (see howling_sim.py) that can mutate the gain array in place for all
future samples. We use that hook to run feature extraction + the policy's
decision at every decision step, exactly like a real-time controller would, and write any gain cut directly into the array the simulator is about
to read next. A cut can only take effect `delay` samples later -- the same
physical latency a real fader/DSP would be stuck with -- which the hook
preserves automatically rather than needing to be modelled separately.

Every clip is re-simulated from its own recorded ground truth rather than
re-run through np.random replay, so it exactly reproduces the original
audio up until the policy starts changing gain:
  * the clean crop is re-sliced from the original source file at the
    recorded crop_start_s (sources.csv + qc_report.csv -- deterministic,
    no RNG needed)
  * the source noise realisation uses the same seeded RNG construction as
    generate_single_instrument_dataset.py ([SEED, s_idx, a_idx, c_idx, 1])
  * the AIR is the same raw file in AIRs/, renormalised to the clip's own
    recorded msg_db and delay (also deterministic, no RNG)

Observations are audio only (hsi_features.FEATURE_NAMES); neither the fader
setting nor the room's msg_db is ever shown to the policy.
So with action always == KEEP this reproduces the original dataset's audio
exactly; policy intervention only changes it from the point of the first
cut onward.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
import howling_sim as hs  # noqa: E402
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB, to_states  # noqa: E402
from generate_single_instrument_dataset import CLIP_S, SEED  # noqa: E402
import hsi_ground_truth as gt  # noqa: E402
import hsi_features as feat  # noqa: E402
import hsi_pomdp as pomdp  # noqa: E402

FS = hs.FS
HOWLING = STATE_NAMES.index("howling")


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


def _score(row, ends, actions, cum_before, base_gain_db, msg_db, thresholds_db) -> dict:
    """Metrics shared by the audio and no-audio simulators.

    * reward: per decision step, -HOWL_PENALTY_PER_S * dt if the true state
      when the agent acted was 'howling', minus CUT_COST_PER_DB_S * dt per dB
      of cut in place during the step (a cut is paid for as long as it lasts).
    * howled: the realised margin (gain array actually used by the loop,
      sample by sample) went below the howling threshold at any sample.
    * false_cuts: cuts made while the true state was 'stable'.
    """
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


def simulate_closed_loop(row: dict, hsi_root: Path, original_file: str, policy,
                         thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    """Re-run one clip's loop with `policy` in the loop, deciding every
    hsi_features.HOP_N samples (the POMDP decision clock). A cut at decision
    sample e is written to g[e:], so it reaches the loudspeaker `delay`
    samples later, like a real fader."""
    s_idx, a_idx, c_idx, delay_samples, msg_db, base_gain_db = _clip_setup(row)
    if feat.HOP_N > delay_samples:
        raise ValueError(f"decision hop {feat.HOP_N} > mixer delay {delay_samples} samples")
    F, _ = hs.normalise_air_to_msg(load_raw_air(hsi_root, a_idx), delay_samples, FS, msg_db)
    v = reconstruct_v(row, original_file, s_idx, a_idx, c_idx)
    n = len(v)
    g = hs.db2lin(base_gain_db)
    ends = feat.decision_ends(n)
    is_decision = set(ends.tolist())

    policy.reset()
    extractor = feat.FeatureExtractor()
    rec = {"actions": [], "cum_before": [], "obs": [], "belief_howling": []}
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
        rec["belief_howling"].append(belief[HOWLING] if belief is not None else np.nan)
        if action == pomdp.CUT:
            cum[0] += pomdp.CUT_STEP_DB
            g_arr[e:] = hs.db2lin(base_gain_db[e:] - cum[0])

    out = hs.simulate_loop(v, F, g, delay_samples, clip=1.0, on_block=on_block,
                           block=feat.HOP_N)
    res = _score(row, ends, np.array(rec["actions"], int), np.array(rec["cum_before"]),
                 base_gain_db, msg_db, thresholds_db)
    res.update(y=out.y, obs=np.array(rec["obs"]),
               belief_howling=np.array(rec["belief_howling"]))
    return res


def simulate_no_audio(row: dict, policy, thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    """Exact evaluation for policies that ignore observations
    (policy.needs_audio is False, e.g. never-cut): every metric depends on
    the gain trajectory alone, so no audio is rendered."""
    if getattr(policy, "needs_audio", True):
        raise ValueError("simulate_no_audio needs a policy that ignores observations")
    _, _, _, _, msg_db, base_gain_db = _clip_setup(row)
    ends = feat.decision_ends(len(base_gain_db))
    policy.reset()
    actions, cum_before = [], []
    cum = 0.0
    for e in ends:
        a = policy.decide(e / FS, None)
        actions.append(a)
        cum_before.append(cum)
        if a == pomdp.CUT:
            cum += pomdp.CUT_STEP_DB
    res = _score(row, ends, np.array(actions, int), np.array(cum_before),
                 base_gain_db, msg_db, thresholds_db)
    res.update(y=None, obs=None, belief_howling=np.full(len(ends), np.nan))
    return res


def run_policy(row: dict, hsi_root: Path, original_file: str, policy,
               thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    """Closed-loop audio simulation if the policy listens, exact no-audio
    evaluation otherwise."""
    if getattr(policy, "needs_audio", True):
        return simulate_closed_loop(row, hsi_root, original_file, policy, thresholds_db)
    return simulate_no_audio(row, policy, thresholds_db)

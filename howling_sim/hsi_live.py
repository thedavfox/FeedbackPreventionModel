"""Truly closed-loop evaluation: the policy's gain cuts are applied to the
REAL simulated loop as it runs, so every later observation actually reflects
earlier actions. This replaces the open-loop approximation in
evaluate_single_instrument.py (where actions were scored against a fixed,
pre-rendered recording and could never change what the agent "heard").

How: howling_sim.simulate_loop already processes the loop in short causal
blocks (block length = the clip's mixer delay) and now takes an on_block
hook (see howling_sim.py) that can mutate the gain array in place for all
future samples. We use that hook to run feature extraction + belief update +
QMDP action selection after every block, exactly like a real-time controller
would, and write any gain cut directly into the array the simulator is about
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

The 4th observation feature (known_gain_db) is the agent's OWN control
signal -- the currently applied gain, known exactly, not inferred from
audio. msg_db itself is still never given to the observation model; it has
to be inferred from the combination of known gain and audio evidence, same
as a real room's unknown feedback margin would have to be.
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


def simulate_closed_loop(row: dict, hsi_root: Path, original_file: str, Q: np.ndarray,
                         means: np.ndarray, stds: np.ndarray, P: np.ndarray,
                         thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    """Re-run one clip's loop with the QMDP policy actually in the loop.
    Returns realised audio, per-block actions/times, and the same three
    metrics as evaluate_single_instrument.py, now causally honest."""
    s_idx = gt.source_index(row["clip"])
    a_idx = int(row["clip"][10:13])
    c_idx = int(row["clip"][13:15])
    delay_samples = max(1, int(round(float(row["delay_ms"]) / 1000 * FS)))
    msg_db = float(row["msg_db"])

    F_raw = load_raw_air(hsi_root, a_idx)
    F, info = hs.normalise_air_to_msg(F_raw, delay_samples, FS, msg_db)
    v = reconstruct_v(row, original_file, s_idx, a_idx, c_idx)

    n = len(v)
    base_gain_db = hs.gain_profile_db(n, FS, float(row["start_gain_db"]), float(row["end_gain_db"]),
                                      float(row["ramp_start_s"]), float(row["ramp_len_s"]))
    g = hs.db2lin(base_gain_db)

    state = {"belief": None, "last_action": None, "cum_cut_db": 0.0,
             "times": [], "actions": [], "cum_cuts": [], "belief_howling": []}
    win = np.hanning(feat.FRAME_N)
    growth_tracker = feat.GrowthTracker()
    hysteresis = pomdp.HysteresisPolicy()

    def on_block(e, y_so_far, g_arr):
        frame = y_so_far[max(0, e - feat.FRAME_N):e]
        if len(frame) < feat.FRAME_N:
            frame = np.r_[np.zeros(feat.FRAME_N - len(frame)), frame]
        howl_val, mag_db = feat.spectral_stats(frame, win)
        growth_val = growth_tracker.update(e / FS, mag_db)
        known_gain_db = base_gain_db[min(e, len(base_gain_db) - 1)] - state["cum_cut_db"]
        obs = np.array([howl_val, feat.loop_score(frame), growth_val, known_gain_db])

        if state["belief"] is None:
            belief = np.zeros(pomdp.N_STATES)
            belief[0] = 1.0   # clip starts well below threshold ("stable")
            lik = pomdp.observation_likelihood(obs, means, stds)
            posterior = belief * lik
            state["belief"] = posterior / posterior.sum() if posterior.sum() > 0 else belief
        else:
            state["belief"] = pomdp.belief_update(state["belief"], state["last_action"], obs,
                                                  P, means, stds)

        action = hysteresis.decide(e / FS, state["belief"], Q)
        state["last_action"] = action
        if action == pomdp.CUT:
            state["cum_cut_db"] += pomdp.CUT_STEP_DB
            g_arr[e:] = hs.db2lin(base_gain_db[e:] - state["cum_cut_db"])

        state["times"].append(e / FS)
        state["actions"].append(action)
        state["cum_cuts"].append(state["cum_cut_db"])
        state["belief_howling"].append(state["belief"][HOWLING])

    out = hs.simulate_loop(v, F, g, delay_samples, clip=1.0, on_block=on_block)

    times = np.array(state["times"])
    actions = np.array(state["actions"])
    cum_cuts_db = np.array(state["cum_cuts"])

    # True state of the REALISED (policy-affected) loop, from the real audio
    sample_idx = (times * FS).astype(int).clip(max=len(out.y) - 1)
    # Realised margin = MSG - (gain actually applied), reconstructed the same
    # way as the gain was applied (base ramp minus whatever was cut so far).
    realised_gain_db = base_gain_db[sample_idx] - cum_cuts_db
    realised_margin = msg_db - realised_gain_db
    realised_states = to_states(realised_margin, thresholds_db)

    howled = bool(np.any(realised_states == HOWLING))
    true_onset = gt.onset_time_s(row, thresholds_db)
    cut_idx = np.nonzero(actions == pomdp.CUT)[0]
    first_cut_time = float(times[cut_idx[0]]) if len(cut_idx) else None
    lead_time = (true_onset - first_cut_time) if (true_onset is not None and
                                                   first_cut_time is not None) else None
    gain_lost_db = float(cum_cuts_db[-1]) if len(cum_cuts_db) else 0.0

    true_margin = gt.margin_curve(row)[sample_idx]

    return {"howled": howled, "lead_time": lead_time, "gain_lost_db": gain_lost_db,
            "n_cuts": int(np.sum(actions == pomdp.CUT)), "y": out.y, "times": times,
            "actions": actions, "true_onset": true_onset,
            "true_margin_db": true_margin, "realised_margin_db": realised_margin,
            "belief_howling": np.array(state["belief_howling"])}

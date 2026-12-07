"""Live-sim/scoring for the multi-input stems POMDP, mirroring
hsi_live_window.LiveSim as closely as possible.

KNOWN SIMPLIFICATION vs the single-instrument pipeline, flagged rather than
glossed over: hsi_live_window.LiveSim actually RE-SIMULATES the acoustic
loop block-by-block with the action's effect (a gain cut) applied live, via
howling_sim.simulate_loop, so later features reflect what the audio would
really sound like after an earlier cut. Doing the equivalent here would mean
reconstructing room_feedback.simulate_live's full MIMO loop (clean sources,
line routing, multi-speaker drive, possibly multi-knot "walk" geometry) live
from the saved RIRs/<clip>.npz fields -- a substantial separate piece of
work, not done in this pass.

This version instead:
  * extracts features from the PRE-RENDERED (no-intervention) mic audio
    directly (hcs_features.extract_features_for_clip) -- correct for
    deciding WHEN to act, since nothing before the first action has been
    touched yet, but a policy cannot see the acoustic consequence of its
    OWN earlier cut while deciding a later one;
  * scores the cut's effect analytically on the known joint margin curve
    (hcs_ground_truth.margin_curve minus the cumulative cut), which is
    EXACT for a broadband cut (it lowers gain uniformly across every
    frequency) -- the same assumption hsi_live_window.LiveSim._score
    already relies on for its own analytic "realised_margin" recomputation,
    so this part is not a simplification, just the same trick reused.
Real closed-loop re-simulation (features reflecting a cut's actual acoustic
effect) is a planned follow-up, not this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import DEFAULT_THRESHOLDS_DB, to_states  # noqa: E402
from hsi_pomdp import CUT_STEP_DB, CUT_COST_PER_DB_S, HOWL_PENALTY_PER_S, STABLE  # noqa: E402
import hcs_ground_truth as gt  # noqa: E402
import hcs_features as feat  # noqa: E402
from hcs_pomdp import KEEP, CUT, HOWLING  # noqa: E402

METRICS = ["howled", "lead_time", "false_cuts", "gain_lost_db", "reward"]
SCALARS = METRICS + ["n_cuts"]


def _score(hcs_root, row, cfg, ends, actions, cum_before, dt: float,
          thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    margin_db, fs = gt.margin_curve(hcs_root, row)
    n = len(margin_db)
    idx = np.minimum(ends, n - 1)
    step = np.where(actions == CUT, CUT_STEP_DB, 0.0)
    cum_after = cum_before + step
    state_before = to_states(margin_db[idx] + cum_before, thresholds_db)
    reward = float(-HOWL_PENALTY_PER_S * dt * np.sum(state_before == HOWLING)
                   - CUT_COST_PER_DB_S * dt * np.sum(cum_after))

    cut_per_sample = np.zeros(n)
    for e, c in zip(ends, step):
        if c:
            cut_per_sample[min(e, n):] += c
    realised_margin_full = margin_db + cut_per_sample
    howled = bool(np.any(to_states(realised_margin_full, thresholds_db) == HOWLING))

    true_onset = gt.onset_time_s(hcs_root, row)
    cut_idx = np.nonzero(actions == CUT)[0]
    first_cut_time = float(ends[cut_idx[0]] / fs) if len(cut_idx) else None
    lead_time = (true_onset - first_cut_time) if (true_onset is not None
                                                   and first_cut_time is not None) else None
    return {"howled": howled, "lead_time": lead_time,
            "gain_lost_db": float(cum_after[-1]) if len(cum_after) else 0.0,
            "n_cuts": int(len(cut_idx)),
            "false_cuts": int(np.sum((actions == CUT) & (state_before == STABLE))),
            "reward": reward, "times": ends / fs, "actions": actions,
            "true_onset": true_onset, "ramp_start_s": gt.ramp_start_s(row)}


def simulate_clip(hcs_root: Path, row: dict, cfg, policy, dt: float,
                  thresholds_db=DEFAULT_THRESHOLDS_DB) -> dict:
    obs_list = feat.extract_features_for_clip(hcs_root, row, cfg)
    margin_db, fs = gt.margin_curve(hcs_root, row)
    ends = cfg.decision_ends(len(margin_db))
    assert len(ends) == len(obs_list), (
        f"{row['clip']}: {len(ends)} decision steps but {len(obs_list)} feature rows")

    policy.reset()
    actions, cum_before = [], []
    cum = 0.0
    for e, obs in zip(ends, obs_list):
        a = policy.decide(e / fs, obs)
        actions.append(a)
        cum_before.append(cum)
        if a == CUT:
            cum += CUT_STEP_DB
    res = _score(hcs_root, row, cfg, ends, np.array(actions, int), np.array(cum_before),
                dt, thresholds_db)
    res["clip"] = row["clip"]
    res["beat"] = row["beat"]
    res["n_mic"] = len(obs_list[0])
    return res

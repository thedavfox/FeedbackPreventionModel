"""Parameterised version of hsi_pomdp_w75.py: build(cfg) returns the
per-window-size time constants (DT_S, GAMMA) and value_iteration, for any
FeatureWindow cfg, instead of one hardcoded 75ms module. See hsi_pomdp_w75.py
for why this is needed at all (DT_S/GAMMA must match the decision clock's
real step length or the per-second howl/cut costs are silently mis-scaled).
Everything else (states, actions, NaiveBayesObs, policies, the wall-clock-
time-based refractory gate) is reused unchanged from hsi_pomdp.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hsi_pomdp import (STATE_NAMES, N_STATES, HOWLING, STABLE, ACTIONS, KEEP, CUT, NOTCH,  # noqa: F401
                       CUT_STEP_DB, CUT_LEVELS, HOWL_PENALTY_PER_S, CUT_COST_PER_DB_S,
                       HORIZON_S, REFRACTORY_S, N_BINS, build_transition_models,
                       NaiveBayesObs, belief_update, Refractory, QMDPPolicy,
                       ThresholdRulePolicy, NeverCutPolicy)
from hsi_features_window import FeatureWindow


def build(cfg: FeatureWindow) -> SimpleNamespace:
    """Returns a namespace with DT_S, GAMMA, step_reward, value_iteration
    for this window size; re-exports everything else from hsi_pomdp."""
    dt_s = cfg.HOP_MS / 1000
    gamma = 1.0 - dt_s / HORIZON_S

    def step_reward(s: int, a: int) -> float:
        r = -HOWL_PENALTY_PER_S * dt_s if s == HOWLING else 0.0
        if a == CUT:
            r -= CUT_COST_PER_DB_S * CUT_STEP_DB * HORIZON_S
        return r

    def value_iteration(P: np.ndarray, gamma_: float = gamma, tol: float = 1e-9,
                        max_iters: int = 200_000) -> np.ndarray:
        R = np.array([[step_reward(s, a) for a in range(P.shape[0])] for s in range(N_STATES)])
        V = np.zeros(N_STATES)
        for _ in range(max_iters):
            V_new = (R + gamma_ * np.einsum("asj,j->sa", P, V)).max(axis=1)
            if np.max(np.abs(V_new - V)) < tol:
                V = V_new
                break
            V = V_new
        return R + gamma_ * np.einsum("asj,j->sa", P, V)

    return SimpleNamespace(
        DT_S=dt_s, GAMMA=gamma, step_reward=step_reward, value_iteration=value_iteration,
        STATE_NAMES=STATE_NAMES, N_STATES=N_STATES, HOWLING=HOWLING, STABLE=STABLE,
        ACTIONS=ACTIONS, KEEP=KEEP, CUT=CUT, NOTCH=NOTCH, CUT_STEP_DB=CUT_STEP_DB,
        CUT_LEVELS=CUT_LEVELS, HOWL_PENALTY_PER_S=HOWL_PENALTY_PER_S,
        CUT_COST_PER_DB_S=CUT_COST_PER_DB_S, HORIZON_S=HORIZON_S, REFRACTORY_S=REFRACTORY_S,
        N_BINS=N_BINS, build_transition_models=build_transition_models,
        NaiveBayesObs=NaiveBayesObs, belief_update=belief_update, Refractory=Refractory,
        QMDPPolicy=QMDPPolicy, ThresholdRulePolicy=ThresholdRulePolicy,
        NeverCutPolicy=NeverCutPolicy)

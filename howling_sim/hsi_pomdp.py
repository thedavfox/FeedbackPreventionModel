"""The audio-only single-instrument feedback POMDP: observation model, reward,
QMDP solve, belief filter and the policies compared in evaluation.

States:  STATE_NAMES = [stable, building, near_threshold, howling], buckets of
         margin = MSG - gain (shared with build_transition_matrix.py).
Actions: KEEP, or CUT the channel gain by CUT_STEP_DB (held from then on).
Step:    one decision every hsi_features.HOP_MS.

Transition model
  * KEEP: P_keep, counted from the training clips on the decision clock
    (build_transition_matrix_single.py): the engineer's fader ramp drifting
    the margin down.
  * CUT: not in the data (the generator never cuts). Assumed: the cut moves
    the state CUT_LEVELS level(s) safer, then it drifts as under KEEP:
        P_cut[s] = P_keep[max(s - CUT_LEVELS, 0)]

Observation model (NaiveBayesObs): per-feature histograms on quantile bins of
the training data, P(o | s) = prod_i P(bin_i(o_i) | s), Laplace-smoothed.
Consecutive 16 ms frames overlap and are far from independent evidence, so
policies temper the log-likelihood by tau in (0, 1] (tuned on training clips).

Reward, in per-second units so it does not depend on the step length:
  * howling costs HOWL_PENALTY_PER_S per second spent howling;
  * a cut costs CUT_COST_PER_DB_S per dB for every second it stays in place.
The state does not carry the cut history, so for planning a cut is charged
once with its discounted cost-to-go, CUT_COST_PER_DB_S * CUT_STEP_DB *
HORIZON_S (exact for a cut that is never released, as here). Evaluation
(hsi_live._score) charges both terms step by step.

Discount: GAMMA = 1 - dt / HORIZON_S, i.e. the agent looks about HORIZON_S
seconds ahead whatever the step length.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES  # noqa: E402
import hsi_features as feat  # noqa: E402

N_STATES = len(STATE_NAMES)
HOWLING = STATE_NAMES.index("howling")
STABLE = STATE_NAMES.index("stable")

ACTIONS = ["keep", "cut", "notch"]
KEEP, CUT, NOTCH = 0, 1, 2     # NOTCH: hsi_notch / hsi_audible (audible-state experiment)

# ----------------------------------------------------------------- globals
DT_S = feat.HOP_MS / 1000
CUT_STEP_DB = 4.0          # gain reduction per CUT
CUT_LEVELS = 1             # severity levels a CUT is assumed to improve
HOWL_PENALTY_PER_S = 100.0
CUT_COST_PER_DB_S = 1.0    # a 4 dB cut held for 12 s costs 48: about half a second of howling
HORIZON_S = 5.0
GAMMA = 1.0 - DT_S / HORIZON_S
REFRACTORY_S = 0.5         # no new cut until the loop delay + ring-down has passed
N_BINS = 10


# ------------------------------------------------------------ transitions
def build_transition_models(P_keep: np.ndarray) -> np.ndarray:
    """Returns P[a, s, s'] for a in {KEEP, CUT}."""
    P = np.zeros((2, N_STATES, N_STATES))
    P[KEEP] = P_keep
    for s in range(N_STATES):
        P[CUT, s] = P_keep[max(s - CUT_LEVELS, 0)]
    return P


# ----------------------------------------------------------------- reward
def step_reward(s: int, a: int) -> float:
    """Planning reward for one decision step (see module docstring)."""
    r = -HOWL_PENALTY_PER_S * DT_S if s == HOWLING else 0.0
    if a == CUT:
        r -= CUT_COST_PER_DB_S * CUT_STEP_DB * HORIZON_S
    return r


def value_iteration(P: np.ndarray, gamma: float = GAMMA, tol: float = 1e-9,
                    max_iters: int = 200_000) -> np.ndarray:
    """MDP value iteration given P[a, s, s']. Returns Q[s, a]."""
    R = np.array([[step_reward(s, a) for a in range(P.shape[0])] for s in range(N_STATES)])
    V = np.zeros(N_STATES)
    for _ in range(max_iters):
        V_new = (R + gamma * np.einsum("asj,j->sa", P, V)).max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return R + gamma * np.einsum("asj,j->sa", P, V)


# ------------------------------------------------------- observation model
class NaiveBayesObs:
    """P(o | s) as a product of per-feature histograms on shared quantile bins."""

    def __init__(self, edges: np.ndarray, log_probs: np.ndarray, feature_names):
        self.edges = np.asarray(edges, float)          # (n_feat, n_bins - 1)
        self.log_probs = np.asarray(log_probs, float)  # (n_states, n_feat, n_bins)
        self.feature_names = list(feature_names)

    @classmethod
    def fit(cls, obs_by_state, feature_names, n_bins: int = N_BINS) -> "NaiveBayesObs":
        pooled = np.concatenate([o for o in obs_by_state if len(o)], axis=0)
        qs = np.linspace(0, 1, n_bins + 1)[1:-1]
        edges = np.quantile(pooled, qs, axis=0).T
        n_feat = pooled.shape[1]
        counts = np.ones((len(obs_by_state), n_feat, n_bins))   # Laplace smoothing
        for s, o in enumerate(obs_by_state):
            if not len(o):
                continue
            for f in range(n_feat):
                b = np.searchsorted(edges[f], o[:, f], side="right")
                np.add.at(counts[s, f], b, 1)
        log_probs = np.log(counts / counts.sum(axis=2, keepdims=True))
        model = cls(edges, log_probs, feature_names)
        model.counts = counts - 1
        return model

    def bins(self, o: np.ndarray) -> np.ndarray:
        return np.array([np.searchsorted(self.edges[f], o[f], side="right")
                         for f in range(len(self.edges))])

    def log_lik(self, o: np.ndarray) -> np.ndarray:
        b = self.bins(o)
        return self.log_probs[:, np.arange(len(b)), b].sum(axis=1)

    def save(self, path, **extra):
        np.savez(path, edges=self.edges, log_probs=self.log_probs,
                 feature_names=np.array(self.feature_names), **extra)

    @classmethod
    def load(cls, path) -> "NaiveBayesObs":
        d = np.load(path)
        return cls(d["edges"], d["log_probs"], [str(x) for x in d["feature_names"]])


def belief_update(belief: np.ndarray, action: int, log_lik: np.ndarray, P: np.ndarray,
                  tau: float) -> np.ndarray:
    predicted = belief @ P[action]
    lik = np.exp(tau * (log_lik - log_lik.max()))
    post = predicted * lik
    total = post.sum()
    return post / total if total > 0 else predicted


# ------------------------------------------------------------------ policies
# Every policy is driven on the decision clock by hsi_live.py: reset() once per
# clip, then decide(t, obs) -> KEEP/CUT each step, obs in feat.FEATURE_NAMES
# order. needs_audio = False means decide() ignores obs, so the policy can be
# scored exactly without rendering audio (hsi_live.simulate_no_audio).
class Refractory:
    """Blocks a new cut until refractory_s after the previous one."""

    def __init__(self, refractory_s: float):
        self.refractory_s = refractory_s
        self.last_cut = -np.inf

    def gate(self, t: float, action: int) -> int:
        if action == CUT and t - self.last_cut < self.refractory_s - 1e-9:
            return KEEP
        if action == CUT:
            self.last_cut = t
        return action


class QMDPPolicy:
    """Belief filter + QMDP action + refractory gate, audio features only."""
    needs_audio = True

    def __init__(self, Q, P, obs_model: NaiveBayesObs, tau: float,
                 refractory_s: float = REFRACTORY_S):
        self.Q, self.P, self.obs_model = Q, P, obs_model
        self.tau, self.refractory_s = tau, refractory_s
        self.reset()

    def reset(self):
        self.belief = None
        self.last_action = KEEP
        self.gate = Refractory(self.refractory_s)

    def decide(self, t: float, obs: np.ndarray) -> int:
        ll = self.obs_model.log_lik(obs)
        if self.belief is None:
            prior = np.zeros(N_STATES)
            prior[STABLE] = 1.0     # clips start well below the limit
            post = prior * np.exp(self.tau * (ll - ll.max()))
            self.belief = post / post.sum() if post.sum() > 0 else prior
        else:
            self.belief = belief_update(self.belief, self.last_action, ll, self.P, self.tau)
        raw = int(np.argmax(self.belief @ self.Q))
        self.last_action = self.gate.gate(t, raw)
        return self.last_action


class ThresholdRulePolicy:
    """Classic detector: act (CUT, or NOTCH at the detected peak) when every
    listed feature is at or above its threshold (e.g. papr, phpr, pnpr,
    ipmp), with the same refractory gate."""
    needs_audio = True

    def __init__(self, thresholds: dict, refractory_s: float = REFRACTORY_S,
                 action: int = CUT):
        self.action = action
        self.thresholds = dict(thresholds)
        self.idx = [(feat.FEATURE_NAMES.index(k), v) for k, v in self.thresholds.items()]
        self.refractory_s = refractory_s
        self.reset()

    def reset(self):
        self.gate = Refractory(self.refractory_s)

    def decide(self, t: float, obs: np.ndarray) -> int:
        raw = CUT if all(obs[i] >= v for i, v in self.idx) else KEEP
        return self.action if self.gate.gate(t, raw) == CUT else KEEP


class NeverCutPolicy:
    """Reference: never intervene (every 'ok' clip howls)."""
    needs_audio = False

    def reset(self):
        pass

    def decide(self, t: float, obs) -> int:
        return KEEP

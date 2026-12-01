"""The single-instrument feedback-avoidance POMDP: reward, QMDP solve, and
belief filtering, on top of the transition/observation models estimated by
build_transition_matrix_single.py and build_observation_model_single.py.

States:  STATE_NAMES = [stable, building, near_threshold, howling] (shared
         with build_transition_matrix.py / hsi_ground_truth.py).
Actions: 0 = keep current gain, 1 = cut gain by CUT_STEP_DB.

Transition model:
  * action 0 (keep): P_keep, estimated empirically from real simulated
    clips (build_transition_matrix_single.py) -- this is the natural drift
    of the margin under the recipe's own fixed gain ramp.
  * action 1 (cut): NOT observed in the dataset -- the generator never cuts
    gain mid-clip, so there's no empirical data for "what if we cut here".
    Modelled analytically as: cutting immediately improves severity by
    CUT_LEVELS state(s), then the (now safer) state drifts for the rest of
    the step exactly like P_keep would from there. I.e.
        P_cut[s] = P_keep[max(s - CUT_LEVELS, 0)]
    This reuses the only transition data we actually have rather than
    inventing a second empirical model, but it is an assumption, not a
    measurement -- revisit if QMDP ends up relying heavily on it.

Reward: R(s, a) = -HOWL_PENALTY if s == 'howling' else 0, minus
        CUT_COST_PER_DB * CUT_STEP_DB if a == cut. Matches the status report:
        "heavy penalty for howling, light penalty per dB of gain cut."
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_transition_matrix import STATE_NAMES  # noqa: E402

N_STATES = len(STATE_NAMES)
HOWLING = STATE_NAMES.index("howling")

ACTIONS = ["keep", "cut"]
KEEP, CUT = 0, 1

# ----------------------------------------------------------------- globals
CUT_STEP_DB = 4.0        # gain reduction applied when action == CUT
CUT_LEVELS = 1           # severity levels CUT is assumed to improve, see module docstring
HOWL_PENALTY = 100.0     # cost incurred per step spent in 'howling'
CUT_COST_PER_DB = 1.0    # cost per dB cut, per step the agent cuts
GAMMA = 0.95


def build_transition_models(P_keep: np.ndarray) -> np.ndarray:
    """Returns P[a, s, s'] for a in {KEEP, CUT}."""
    P = np.zeros((2, N_STATES, N_STATES))
    P[KEEP] = P_keep
    for s in range(N_STATES):
        P[CUT, s] = P_keep[max(s - CUT_LEVELS, 0)]
    return P


def reward(s: int, a: int) -> float:
    cost = HOWL_PENALTY if s == HOWLING else 0.0
    if a == CUT:
        cost += CUT_COST_PER_DB * CUT_STEP_DB
    return -cost


def value_iteration(P: np.ndarray, gamma: float = GAMMA, tol: float = 1e-6,
                    max_iters: int = 10_000) -> np.ndarray:
    """Standard MDP value iteration given P[a, s, s']. Returns Q[s, a]."""
    n_actions = P.shape[0]
    R = np.array([[reward(s, a) for a in range(n_actions)] for s in range(N_STATES)])
    V = np.zeros(N_STATES)
    for _ in range(max_iters):
        Q = R + gamma * np.einsum("asj,j->sa", P, V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = R + gamma * np.einsum("asj,j->sa", P, V)
    return Q


def gaussian_loglik(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    z = (x - mean) / std
    return float(-0.5 * np.sum(z ** 2) - np.sum(np.log(std)))


def observation_likelihood(obs: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """P(obs | s) up to a constant, for each state, from the fitted Gaussians."""
    ll = np.array([gaussian_loglik(obs, means[s], stds[s]) for s in range(N_STATES)])
    ll -= ll.max()   # numerically stable
    lik = np.exp(ll)
    return lik / lik.sum()


def belief_update(belief: np.ndarray, action: int, obs: np.ndarray, P: np.ndarray,
                  means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    predicted = belief @ P[action]
    lik = observation_likelihood(obs, means, stds)
    posterior = predicted * lik
    total = posterior.sum()
    return posterior / total if total > 0 else predicted


def qmdp_action(belief: np.ndarray, Q: np.ndarray) -> int:
    return int(np.argmax(belief @ Q))


HYSTERESIS_S = 0.0   # how long QMDP must keep preferring CUT before it's actually taken.
# Was 0.4s, needed to filter noisy audio-only features. Once known_gain_db was added as an
# observation (a clean, well-separated signal -- see the conversation with David), 0.4s of
# hysteresis was found to eat nearly all the available lead time for no remaining benefit:
# at 0.4s, held-out howling rate was 0.669; at 0.0s it was 0.287, with premature triggers
# actually LOWER (10% of clips vs the ~67% seen with the old noisy audio-only features).
# Revisit only if a future feature reintroduces single-frame noise sensitive enough to need it.


class HysteresisPolicy:
    """Gates qmdp_action so a single/brief noisy frame can't flip the action
    to CUT by itself. Found necessary empirically: belief_update has no
    inertia, and a frame-by-frame Bayesian update on noisy per-frame
    features (same std-dev roughly for 'stable' and 'howling') lets belief
    bleed steadily away from 'stable' even on ordinary audio, flipping the
    raw QMDP action within ~0.5s on about half of all clips. Requiring the
    raw action to consistently prefer CUT for HYSTERESIS_S seconds (not
    frames, since the live simulator's decision cadence isn't a fixed hop --
    see hsi_live.py) filters out that transient bleed while still reacting
    quickly to a real, sustained rise."""

    def __init__(self, hysteresis_s: float = HYSTERESIS_S):
        self.hysteresis_s = hysteresis_s
        self.streak_start: float | None = None

    def decide(self, t: float, belief: np.ndarray, Q: np.ndarray) -> int:
        raw = qmdp_action(belief, Q)
        if raw == KEEP:
            self.streak_start = None
            return KEEP
        if self.streak_start is None:
            self.streak_start = t
        return CUT if (t - self.streak_start) >= self.hysteresis_s else KEEP

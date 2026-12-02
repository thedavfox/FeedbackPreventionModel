"""Audible howl states and the semi-MDP notch POMDP
(docs/plan_audio_only.md, changes 1, 3 and 4).

Hidden state = what a listener would hear, not the loop margin:
  NONE, EMERGING, LOUD, from the howl rise R(t): per 64 ms frame on the 16 ms
  decision clock, the largest excess (dB) of the mic signal y over the clean
  source v, over bins 60-7800 Hz. The clean reference per bin is v's
  REF_PERCENTILE level over the clip, floored REF_FLOOR_DB below v's typical
  frame peak so near-silent bins cannot inflate R. The simulator knows v, so
  R is exact ground truth; the policy never sees it.

Reward: LOUD_PER_S per second loud, EMERGING_PER_S per second emerging,
and LOSS_COST_PER_DB_S per dB of music loudness removed (cuts and notches
alike: the clean source through the current cut and notch bank), per second.

Model (fitted from exploration runs through the simulator, change 4):
  * P_keep:  one-step transitions with no intervention at all (the room's
             natural dynamics), from no-intervention runs of the training
             clips. Exploration runs cannot supply this: their rule fires
             before howls get loud, and later steps are shaped by notches
             that stay in the loop.
  * P_hold:  one-step transitions during the HOLD_STEPS after a notch
  * P_macro: state at a notch decision -> state HOLD_STEPS later
  * R_macro: discounted howl cost over the hold, from the data, minus the
             mean music loss a notch adds, charged over the horizon
The notch is a macro-action (semi-MDP): Q(s, notch) = R_macro(s) +
gamma^HOLD_STEPS * sum_s' P_macro(s'|s) V(s').
"""
from __future__ import annotations

import numpy as np

import hsi_features as feat
import hsi_pomdp as pomdp

AUDIBLE_NAMES = ["none", "emerging", "loud"]
NONE, EMERGING, LOUD = 0, 1, 2
N_AUD = len(AUDIBLE_NAMES)

# Calibrated on 120 training clips with no intervention (calibrate_audible.py):
# before the ramp R has median 2.2 dB, 95th pct 12.3, 99th 17.6; more than 2 s
# after onset its 5th pct is 17.9 and median 44.2.
# R jitters frame to frame, so states use hysteresis: enter at *_DB, leave
# below *_OFF_DB. Without it the labels flicker around the thresholds and the
# fitted P_keep claims loud howls end on their own within a few steps.
EMERGING_DB = 15.0
LOUD_DB = 30.0
EMERGING_OFF_DB = 8.0
LOUD_OFF_DB = 22.0
REF_PERCENTILE = 95
REF_FLOOR_DB = 30.0

LOUD_PER_S = 100.0
EMERGING_PER_S = 20.0
LOSS_COST_PER_DB_S = 1.0       # same as the broadband cut cost (1 per dB per second)
HOLD_STEPS = int(round(pomdp.REFRACTORY_S / pomdp.DT_S))
DEFAULT_NOTCH_LOSS_DB = 0.3    # used only if the logs carry no loss series

_K_MIN = int(np.ceil(feat.F_MIN_HZ * feat.FRAME_N / feat.FS))
_K_MAX = int(np.floor(feat.F_MAX_HZ * feat.FRAME_N / feat.FS))


# ------------------------------------------------------------ ground truth
def frame_power_db(x: np.ndarray) -> np.ndarray:
    """(n_decisions, n_bins) dB power of the frames ending at decision_ends."""
    ends = feat.decision_ends(len(x))
    idx = ends[:, None] - feat.FRAME_N + np.arange(feat.FRAME_N)[None, :]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(feat.FRAME_N), axis=1)) ** 2
    return 10 * np.log10(spec + feat.EPS)


def howl_rise(y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(t) in dB per decision step (see module docstring)."""
    Ly = frame_power_db(y)[:, _K_MIN:_K_MAX + 1]
    Lv = frame_power_db(v)[:, _K_MIN:_K_MAX + 1]
    ref = np.percentile(Lv, REF_PERCENTILE, axis=0)
    floor = np.median(Lv.max(axis=1)) - REF_FLOOR_DB
    return (Ly - np.maximum(ref, floor)[None, :]).max(axis=1)


def to_audible_states(r: np.ndarray) -> np.ndarray:
    """NONE/EMERGING/LOUD per step from R, with hysteresis (causal)."""
    out = np.zeros(len(r), int)
    s = NONE
    for i, x in enumerate(r):
        if x >= LOUD_DB:
            s = LOUD
        elif s == LOUD and x < LOUD_OFF_DB:
            s = EMERGING if x >= EMERGING_OFF_DB else NONE
        elif s == NONE and x >= EMERGING_DB:
            s = EMERGING
        elif s == EMERGING and x < EMERGING_OFF_DB:
            s = NONE
        out[i] = s
    return out


def howl_cost(states: np.ndarray) -> np.ndarray:
    """Per-step reward from audible howl alone (<= 0)."""
    dt = pomdp.DT_S
    return -dt * (LOUD_PER_S * (states == LOUD) + EMERGING_PER_S * (states == EMERGING))


# -------------------------------------------------------------- model fitting
def estimate_counts(logs, hold_steps: int = HOLD_STEPS, gamma: float = pomdp.GAMMA,
                    natural_logs=None) -> dict:
    """Transition counts and macro rewards from exploration logs.
    Each log: states (n,), actions (n,) with pomdp.NOTCH for notches.
    natural_logs (no-intervention runs), if given, supply the keep counts;
    otherwise keep counts come from exploration steps before the first
    intervention."""
    keep = np.zeros((N_AUD, N_AUD))
    hold = np.zeros((N_AUD, N_AUD))
    macro = np.zeros((N_AUD, N_AUD))
    macro_r = np.zeros(N_AUD)
    macro_n = np.zeros(N_AUD)
    loss_jumps = []
    disc = gamma ** np.arange(hold_steps)
    for log in logs:
        s, a = np.asarray(log["states"]), np.asarray(log["actions"])
        n = len(s)
        in_hold = np.zeros(n, bool)
        acts = np.nonzero(a != pomdp.KEEP)[0]
        first = acts[0] if len(acts) else n
        if "loss" in log:
            loss = np.asarray(log["loss"])
            loss_jumps += [loss[t] - (loss[t - 1] if t else 0.0)
                           for t in np.nonzero(a == pomdp.NOTCH)[0]]
        for t in np.nonzero(a == pomdp.NOTCH)[0]:
            in_hold[t:t + hold_steps] = True
            if t + hold_steps < n:
                macro[s[t], s[t + hold_steps]] += 1
                macro_r[s[t]] += float(disc @ howl_cost(s[t:t + hold_steps]))
                macro_n[s[t]] += 1
        for t in range(n - 1):
            if in_hold[t]:
                hold[s[t], s[t + 1]] += 1
            elif t < first:
                keep[s[t], s[t + 1]] += 1
    if natural_logs is not None:
        keep = np.zeros((N_AUD, N_AUD))
        for log in natural_logs:
            s = np.asarray(log["states"])
            np.add.at(keep, (s[:-1], s[1:]), 1)
    notch_loss = float(np.mean(loss_jumps)) if loss_jumps else DEFAULT_NOTCH_LOSS_DB
    return {"keep": keep, "hold": hold, "macro": macro, "macro_r": macro_r, "macro_n": macro_n,
            "notch_loss_db": notch_loss}


def fit_models(logs, hold_steps: int = HOLD_STEPS, gamma: float = pomdp.GAMMA,
               natural_logs=None) -> dict:
    c = estimate_counts(logs, hold_steps, gamma, natural_logs)
    norm = lambda m: (m + 1) / (m + 1).sum(axis=1, keepdims=True)   # noqa: E731 Laplace
    R_keep = howl_cost(np.arange(N_AUD))
    disc_sum = (1 - gamma ** hold_steps) / (1 - gamma)
    notch_cost = LOSS_COST_PER_DB_S * pomdp.DT_S * c["notch_loss_db"] / (1 - gamma)
    R_macro = np.where(c["macro_n"] > 0, c["macro_r"] / np.maximum(c["macro_n"], 1),
                       R_keep * disc_sum) - notch_cost
    return {"P_keep": norm(c["keep"]), "P_hold": norm(c["hold"]), "P_macro": norm(c["macro"]),
            "R_keep": R_keep, "R_macro": R_macro, **{f"counts_{k}": v for k, v in c.items()}}


def semi_mdp_q(P_keep, P_macro, R_keep, R_macro, hold_steps: int = HOLD_STEPS,
               gamma: float = pomdp.GAMMA, tol: float = 1e-9, max_iters: int = 200_000):
    """Q[s, a], a = 0 keep (one step), 1 notch (macro of hold_steps)."""
    V = np.zeros(N_AUD)
    gK = gamma ** hold_steps
    for _ in range(max_iters):
        Q = np.stack([R_keep + gamma * P_keep @ V, R_macro + gK * P_macro @ V], axis=1)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return np.stack([R_keep + gamma * P_keep @ V, R_macro + gK * P_macro @ V], axis=1)


def paired_macro_counts(single_logs, natural_logs, hold_steps: int = HOLD_STEPS,
                        gamma: float = pomdp.GAMMA) -> dict:
    """Notch vs no notch from the same clip at the same step. single_logs[i]
    has exactly one notch; natural_logs[i] is the same clip with none. The
    two runs are identical up to the notch, so both start in the same state."""
    out = {k: np.zeros((N_AUD, N_AUD)) for k in ("keep", "notch")}
    cost = {k: np.zeros(N_AUD) for k in ("keep", "notch")}
    disc = gamma ** np.arange(hold_steps)
    for one, nat in zip(single_logs, natural_logs):
        t = int(np.flatnonzero(np.asarray(one["actions"]) == pomdp.NOTCH)[0])
        if t + hold_steps >= len(nat["states"]):
            continue
        s0 = nat["states"][t]
        for k, st in (("keep", nat["states"]), ("notch", one["states"])):
            out[k][s0, st[t + hold_steps]] += 1
            cost[k][s0] += float(disc @ howl_cost(np.asarray(st[t:t + hold_steps])))
    n = np.maximum(out["keep"].sum(axis=1), 1)
    return {**out, "r_keep": cost["keep"] / n, "r_notch": cost["notch"] / n,
            "n": out["keep"].sum(axis=1)}


def paired_macro_q(P_keep_m, R_keep_m, P_notch_m, R_notch_m, hold_steps: int = HOLD_STEPS,
                   gamma: float = pomdp.GAMMA, n_iter: int = 20_000):
    """Q[s, a] with keep and notch both taken as hold_steps-long macro-actions."""
    gK, V = gamma ** hold_steps, np.zeros(N_AUD)
    for _ in range(n_iter):
        Q = np.stack([R_keep_m + gK * P_keep_m @ V, R_notch_m + gK * P_notch_m @ V], axis=1)
        V = Q.max(axis=1)
    return Q


# ------------------------------------------------------------------ policies
class AudibleQMDPPolicy:
    """Belief over audible states + semi-MDP QMDP; NOTCH then hold.
    act_bias is the sensitivity: notch when Q(notch) > Q(keep) - act_bias
    (reward units; 0 = plain QMDP, larger = acts on weaker evidence)."""
    needs_audio = True

    def __init__(self, Q, P_keep, P_hold, obs_model, tau: float,
                 hold_steps: int = HOLD_STEPS, act_bias: float = 0.0):
        self.Q, self.P_keep, self.P_hold = Q, P_keep, P_hold
        self.act_bias = float(act_bias)
        self.obs_model, self.tau, self.hold_steps = obs_model, tau, hold_steps
        self.reset()

    def reset(self):
        self.belief = None
        self.since_notch = np.inf
        self.last_action = pomdp.KEEP

    def decide(self, t: float, obs: np.ndarray) -> int:
        ll = self.obs_model.log_lik(obs)
        lik = np.exp(self.tau * (ll - ll.max()))
        if self.belief is None:
            prior = np.zeros(N_AUD)
            prior[NONE] = 1.0
            post = prior * lik
        else:
            self.since_notch += 1
            P = self.P_hold if 1 <= self.since_notch <= self.hold_steps else self.P_keep
            post = (self.belief @ P) * lik
        self.belief = post / post.sum() if post.sum() > 0 else post
        if self.since_notch < self.hold_steps:
            action = pomdp.KEEP
        else:
            q_keep, q_notch = self.belief @ self.Q
            action = pomdp.NOTCH if q_notch + self.act_bias > q_keep else pomdp.KEEP
        if action == pomdp.NOTCH:
            self.since_notch = 0
        self.last_action = action
        return action


class ExplorePolicy:
    """Exploration for model fitting: a lenient threshold rule plus random
    notches with probability eps per free step; same hold after a notch."""
    needs_audio = True

    def __init__(self, thresholds: dict, eps: float, seed: int,
                 hold_steps: int = HOLD_STEPS):
        self.rule = pomdp.ThresholdRulePolicy(thresholds, refractory_s=0.0,
                                              action=pomdp.NOTCH)
        self.eps, self.seed, self.hold_steps = eps, seed, hold_steps
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.since_notch = np.inf

    def decide(self, t: float, obs: np.ndarray) -> int:
        self.since_notch += 1
        if self.since_notch < self.hold_steps:
            return pomdp.KEEP
        fire = self.rule.decide(t, obs) == pomdp.NOTCH or self.rng.random() < self.eps
        if fire:
            self.since_notch = 0
            return pomdp.NOTCH
        return pomdp.KEEP


class RandomExplorePolicy:
    """Exploration whose notch times do not depend on the audio: silent until
    a random start step, then notches with probability prob per free step.
    A rule-driven explorer notches in 'emerging' mostly on the worst howls, so
    its notch outcomes are not comparable with the no-intervention keep
    dynamics (confounding); random times make them comparable."""
    needs_audio = True

    def __init__(self, prob: float, seed: int, n_steps: int,
                 hold_steps: int = HOLD_STEPS):
        self.prob, self.seed = prob, seed
        self.n_steps, self.hold_steps = n_steps, hold_steps
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.start = int(self.rng.integers(0, self.n_steps))
        self.k = -1
        self.since_notch = np.inf

    def decide(self, t: float, obs: np.ndarray) -> int:
        self.k += 1
        self.since_notch += 1
        if self.k < self.start or self.since_notch < self.hold_steps:
            return pomdp.KEEP
        if self.k == self.start or self.rng.random() < self.prob:
            self.since_notch = 0
            return pomdp.NOTCH
        return pomdp.KEEP

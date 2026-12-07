"""POMDP for the multi-input (multitrack stems, HCS) feedback-detection case.

Design (conversation with David, 2026-12-05/06):
  * Stability is a property of the SHARED, coupled PA/room loop (confirmed in
    room_feedback.py: the loudspeaker drive is R.T @ (all mic'd channels) +
    all line tracks, and mimo_msg computes ONE joint eigenvalue margin for
    the whole n_mic x n_mic loop matrix) -- not decomposable per instrument.
    So there is ONE shared hidden state (stable/building/near_threshold/
    howling), exactly hsi_pomdp.py's margin-severity states, unchanged.
    Transition dynamics, reward, discount, and value iteration are therefore
    reused from hsi_pomdp_window.py as-is: nothing about them depends on how
    many mics are open, only on the margin trajectory, which is a single
    number regardless of n_mic.
  * What genuinely differs is the OBSERVATION: instead of exactly one
    feature vector, you get one PER OPEN MIC CHANNEL (1 or 2 in this
    dataset -- line/non-mic'd tracks are never separately observable, see
    the "why can't all of them be mic channels" conversation), each using
    the SAME 6 single-instrument features (a channel's PAPR being high
    means the same thing about the shared state no matter which physical
    mic it came from), PLUS a cross-mic coupling feature when there are 2
    channels (do their candidate howl peaks coincide in frequency -- a much
    stronger joint-instability signal than either channel alone). With only
    1 mic'd channel there is nothing to couple, so that term contributes 0.

This file only adds what's new (MultiObs, MultiChannelNaiveBayesObs,
MultiChannelThresholdRulePolicy) and re-exports everything else unchanged
from hsi_pomdp_window.py, which is already window-size-parameterised.
hsi_pomdp.QMDPPolicy, Refractory, NeverCutPolicy, belief_update are reused
UNTOUCHED -- they only ever call obs_model.log_lik(obs) and don't care what
"obs" actually contains, so MultiChannelNaiveBayesObs just needs to present
that same .log_lik(obs) interface.

Still needed before this is trainable/runnable end-to-end (separate, later
files -- see memory [[multitrack-evaluation-plan]] / [[multitrack-dataset-status]]):
  * a ground-truth loader for the stems qc_report.csv/sources.csv/per-clip
    CSVs (margin_curve, onset_time_s, mic_stems per clip) -- analogous to
    hsi_ground_truth.py
  * a feature extractor that runs hsi_features_window per mic'd channel's
    audio file and computes the coupling feature -- analogous to
    hsi_features_window.py
  * a script that fits MultiChannelNaiveBayesObs.fit() from real training
    clips, and an evaluate/live-sim script -- analogous to
    build_observation_model_window.py / evaluate_single_instrument_window.py
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

import hsi_pomdp_window
from hsi_pomdp import (STATE_NAMES, N_STATES, HOWLING, STABLE, ACTIONS, KEEP, CUT, NOTCH,  # noqa: F401
                       N_BINS, NaiveBayesObs, belief_update, Refractory, QMDPPolicy,
                       NeverCutPolicy, REFRACTORY_S)
from hsi_features_window import FeatureWindow

COUPLING_FEATURE_NAME = "peak_coherence"


def build(cfg: FeatureWindow) -> SimpleNamespace:
    """States/transition/reward/value_iteration are window-size-dependent but
    NOT multi-input-dependent, so this is exactly hsi_pomdp_window.build(cfg)
    -- re-exported here under the multi-input module so callers only need to
    import one thing."""
    return hsi_pomdp_window.build(cfg)


@dataclass
class MultiObs:
    """One decision step's observation for a clip with 1 or 2 open mics.
    channels: one FEATURE_NAMES-ordered vector per mic'd channel (len 1 or 2).
    coupling: scalar cross-mic coupling feature, or None when len(channels)==1
    (nothing to couple with a single channel)."""
    channels: list
    coupling: float | None = None

    def __len__(self):
        return len(self.channels)


class MultiChannelNaiveBayesObs:
    """P(o | s) for a variable number of mic channels, built from the SAME
    per-feature histograms hsi_pomdp.NaiveBayesObs already uses (channels
    are pooled across mic slots when fitting -- being mic #1 vs mic #2 isn't
    meaningful, so there's no per-slot model), combined by summing their
    log-likelihoods (naive-Bayes conditional independence given the shared
    state), plus a second, separate 1-D histogram on the coupling feature
    that only contributes when a clip actually has 2 channels."""

    def __init__(self, channel_obs: NaiveBayesObs, coupling_obs: NaiveBayesObs):
        self.channel_obs = channel_obs
        self.coupling_obs = coupling_obs

    @classmethod
    def fit(cls, channel_obs_by_state, coupling_obs_by_state, feature_names,
           n_bins: int = N_BINS) -> "MultiChannelNaiveBayesObs":
        """channel_obs_by_state: list (len N_STATES) of (n_i, n_feat) arrays,
        POOLED ACROSS every mic'd channel of every clip in that state --
        i.e. a clip with 2 mic'd channels contributes 2 rows per decision
        step it spends in that state, not 1.
        coupling_obs_by_state: list (len N_STATES) of (n_j, 1) arrays, one
        row per decision step of a 2-MIC clip in that state (1-mic clips
        contribute nothing here, since there is no coupling feature then)."""
        channel_model = NaiveBayesObs.fit(channel_obs_by_state, feature_names, n_bins)
        coupling_model = NaiveBayesObs.fit(coupling_obs_by_state, [COUPLING_FEATURE_NAME], n_bins)
        return cls(channel_model, coupling_model)

    def log_lik(self, obs: MultiObs) -> np.ndarray:
        ll = np.zeros(self.channel_obs.log_probs.shape[0])
        for o in obs.channels:
            ll = ll + self.channel_obs.log_lik(np.asarray(o, float))
        if obs.coupling is not None:
            ll = ll + self.coupling_obs.log_lik(np.array([obs.coupling], float))
        return ll

    def save(self, path, **extra):
        np.savez(path, channel_edges=self.channel_obs.edges,
                 channel_log_probs=self.channel_obs.log_probs,
                 channel_feature_names=np.array(self.channel_obs.feature_names),
                 coupling_edges=self.coupling_obs.edges,
                 coupling_log_probs=self.coupling_obs.log_probs, **extra)

    @classmethod
    def load(cls, path) -> "MultiChannelNaiveBayesObs":
        d = np.load(path)
        channel_model = NaiveBayesObs(d["channel_edges"], d["channel_log_probs"],
                                      [str(x) for x in d["channel_feature_names"]])
        coupling_model = NaiveBayesObs(d["coupling_edges"], d["coupling_log_probs"],
                                       [COUPLING_FEATURE_NAME])
        return cls(channel_model, coupling_model)


class MultiChannelThresholdRulePolicy:
    """Rule baseline for multi-input: act if ANY open mic channel, on its
    own, crosses the single-instrument-style thresholds -- "if any one mic
    looks dangerous, act" (deliberately simple; this is the baseline the new
    POMDP has to beat, not the sophisticated option -- see
    [[multitrack-evaluation-plan]])."""
    needs_audio = True

    def __init__(self, thresholds: dict, feature_names, refractory_s: float = REFRACTORY_S,
                action: int = CUT):
        self.action = action
        self.idx = [(feature_names.index(k), v) for k, v in thresholds.items()]
        self.refractory_s = refractory_s
        self.reset()

    def reset(self):
        self.gate = Refractory(self.refractory_s)

    def decide(self, t: float, obs: MultiObs) -> int:
        raw = CUT if any(all(o[i] >= v for i, v in self.idx) for o in obs.channels) else KEEP
        return self.action if self.gate.gate(t, raw) == CUT else KEEP

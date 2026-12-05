"""Parameterised version of hsi_ground_truth_w75.py's two decision-clock
functions: decision_index/decision_states now take an explicit FeatureWindow
cfg instead of being hardcoded to one window size. Everything else
(margin_curve, gain_curve, onset_time_s -- all sample-indexed, not
decision-clock-indexed) is reused unchanged from hsi_ground_truth.py.
"""
from __future__ import annotations

import numpy as np

from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB, to_states  # noqa: F401
from hsi_ground_truth import (FS, source_index, load_qc_report, load_sources,  # noqa: F401
                              load_sources_full, clip_split, margin_curve,
                              states_for_clip, gain_curve, onset_time_s)
from hsi_features_window import FeatureWindow


def decision_index(n: int, cfg: FeatureWindow) -> np.ndarray:
    return np.minimum(cfg.decision_ends(n), n - 1)


def decision_states(row: dict, cfg: FeatureWindow,
                    thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    margin = margin_curve(row)
    return to_states(margin[decision_index(len(margin), cfg)], thresholds_db)

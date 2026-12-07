"""Ground-truth margin/state/split reconstruction for the multi-input stems
dataset (Howling_Corrupted_Stems_HCS), analogous to hsi_ground_truth.py.

margin(t) = MSG(t) - gain(t) is reused UNCHANGED from build_transition_matrix.py
(margin_curve/to_states/STATE_NAMES/DEFAULT_THRESHOLDS_DB) -- that already
computes the correct SHARED joint-loop margin from RIRs/<clip>.npz via
room_feedback.mimo_msg, exactly what hcs_pomdp.py's single hidden state needs
(see hcs_pomdp.py's docstring for why the state is shared, not per-mic).

Two things that ARE new here, vs the single-instrument HSI ground truth:
  * ramp_start_s isn't a per-clip randomised column like HSI's -- it's one of
    two FIXED constants in room_feedback.py depending on scenario:
    T_RAMP=8.0s (fader: gain starts climbing) or WALK_T0=6.0s (walk: the
    performer starts moving). Before this, NOTHING is changing yet, same
    "false alarm, full stop" meaning as HSI's ramp_start_s.
  * which stem file(s) are the mic'd channel(s) for a clip varies (1 or 2),
    read from the clip's own per-clip CSV's "Role" column (mic_stems_for_clip)
    -- the feature extractor needs this to know which audio file(s) to load.

split is per BEAT (see assign_stems_split.py and the "every clip mixes the
whole beat's tracks together" conversation -- track-level splitting would
still leak audio between train/test, so beat is the only safe + correct
grouping unit here), not per individual track like HSI's per-source split.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import room_feedback as rf  # noqa: E402
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB, to_states  # noqa: E402,F401
from build_transition_matrix import margin_curve as _margin_curve_from_npz  # noqa: E402
from generate_stems_dataset import CLIP_S  # noqa: E402

RAMP_START_S = {"fader": rf.T_RAMP, "walk": rf.WALK_T0}


def load_qc_report(hcs_root: Path) -> list[dict]:
    with open(hcs_root / "qc_report.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_beat_splits(hcs_root: Path) -> dict[str, str]:
    """beat -> 'train'/'test', from sources.csv's split column
    (assign_stems_split.py; same value for every row of a given beat)."""
    with open(hcs_root / "sources.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "split" not in rows[0]:
        raise SystemExit("sources.csv has no 'split' column -- run assign_stems_split.py first")
    return {row["beat"]: row["split"] for row in rows}


def clip_split(row: dict, beat_splits: dict[str, str]) -> str:
    return beat_splits[row["beat"]]


def mic_stems_for_clip(hcs_root: Path, row: dict) -> list[str]:
    """Stem filenames (e.g. '02.wav') that are the mic'd channel(s) for this
    clip, in a stable order, read from the clip's own <clip>.csv."""
    folder = "Music" if row["status"] == "ok" else "Rejected"
    csv_path = hcs_root / folder / row["clip"] / f"{row['clip']}.csv"
    with open(csv_path, newline="") as f:
        return [r["Stem file"] for r in csv.DictReader(f) if r["Role"] == "mic"]


def ramp_start_s(row: dict) -> float:
    try:
        return RAMP_START_S[row["scenario"]]
    except KeyError:
        raise ValueError(f"unknown scenario {row['scenario']!r} for clip {row['clip']}")


def margin_curve(hcs_root: Path, row: dict) -> tuple[np.ndarray, int]:
    """(margin_db per sample, fs) for one clip's SHARED joint-loop margin,
    straight from RIRs/<clip>.npz -- no audio needed, exactly
    build_transition_matrix.margin_curve, just resolved by clip name."""
    npz_path = hcs_root / "RIRs" / f"{row['clip']}.npz"
    return _margin_curve_from_npz(npz_path)


def states_for_clip(hcs_root: Path, row: dict,
                    thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    margin_db, _ = margin_curve(hcs_root, row)
    return to_states(margin_db, thresholds_db)


def onset_time_s(hcs_root: Path, row: dict) -> float | None:
    """The generator's own instability-onset time for this clip, read
    directly from qc_report.csv -- NOT re-derived from margin_curve.

    For "walk" clips, margin_curve's 6-knot MSG interpolation (inherited from
    build_transition_matrix.py, which only needs transition COUNTS, not an
    exact instant) disagrees with the generator's own 41-point-fine
    interpolation by ~0.5-0.8s (confirmed against real clips) -- MSG is a
    nonlinear function of the room geometry, so interpolating MSG values at
    6 knots isn't the same as interpolating the geometry then recomputing
    MSG at finer points, which is what the generator actually did when it
    picked this clip's onset and labelled it "ok". Since onset_s is already
    stored exactly (here and in RIRs/<clip>.npz) there's no reason to accept
    that approximation for the one number before-ramp/legit/too-late scoring
    depends on most; margin_curve's coarser trajectory is still fine for the
    transition-matrix TRAINING use case it already serves."""
    return float(row["onset_s"]) if row.get("onset_s") else None


def decision_index(n: int, cfg) -> np.ndarray:
    """Sample index each decision is labelled at, for a given FeatureWindow
    cfg (hsi_features_window.FeatureWindow) -- same convention as
    hsi_ground_truth.decision_index, just parameterised instead of hardcoded
    to one window size since there's no fixed native clock here."""
    return np.minimum(cfg.decision_ends(n), n - 1)


def decision_states(hcs_root: Path, row: dict, cfg,
                    thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    """True hidden state (shared margin) at every decision step, no
    intervention."""
    margin_db, _ = margin_curve(hcs_root, row)
    idx = decision_index(len(margin_db), cfg)
    return to_states(margin_db[idx], thresholds_db)

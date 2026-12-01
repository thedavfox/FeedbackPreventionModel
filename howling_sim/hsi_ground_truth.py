"""Ground-truth margin/state reconstruction for the single-instrument dataset.

Unlike the HCS stems dataset (build_transition_matrix.py), a single-instrument
clip doesn't need RIRs/<clip>.npz to recover margin(t) = MSG(t) - gain(t):
every clip's AIR is normalised to its own recorded msg_db (qc_report.csv --
randomised per clip, NOT a fixed constant: an earlier version of the
generator fixed MSG at 10.0 dB for every clip, which would have made "cut
when known gain exceeds 10dB" a perfect, audio-free detector -- a dataset
artifact, not a real result, since real rooms' margins vary and aren't known
in advance), and the gain trajectory is fully described by the numbers
already written to qc_report.csv (start_gain_db, end_gain_db, ramp_start_s,
ramp_len_s). So margin(t) is just msg_db - gain_profile_db(...) -- no audio
needed, reused directly from howling_sim.gain_profile_db.

Re-exports STATE_NAMES / DEFAULT_THRESHOLDS_DB / to_states from
build_transition_matrix.py so there's one definition of the 4 severity
states shared by both datasets.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import howling_sim as hs  # noqa: E402
from build_transition_matrix import STATE_NAMES, DEFAULT_THRESHOLDS_DB, to_states  # noqa: E402
from generate_single_instrument_dataset import CLIP_S  # noqa: E402

FS = hs.FS
CLIP_NAME_RE = re.compile(r"single_(\d{3})(\d{3})(\d{2})")


def source_index(clip_name: str) -> int:
    m = CLIP_NAME_RE.match(clip_name)
    if not m:
        raise ValueError(f"unrecognised clip name {clip_name!r}")
    return int(m.group(1))


def load_qc_report(hsi_root: Path) -> list[dict]:
    with open(hsi_root / "qc_report.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_sources(hsi_root: Path) -> dict[str, str]:
    """instr_SSS.wav -> split ('train'/'test')."""
    with open(hsi_root / "sources.csv", newline="") as f:
        return {row["source"]: row["split"] for row in csv.DictReader(f)}


def load_sources_full(hsi_root: Path) -> dict[str, dict]:
    """instr_SSS.wav -> full sources.csv row (split, original_file, beat)."""
    with open(hsi_root / "sources.csv", newline="") as f:
        return {row["source"]: row for row in csv.DictReader(f)}


def clip_split(row: dict, sources: dict[str, str]) -> str:
    s_idx = source_index(row["clip"])
    return sources[f"instr_{s_idx:03d}.wav"]


def margin_curve(row: dict, fs: int = FS) -> np.ndarray:
    """Per-sample distance-to-instability (dB) for one HSI clip, from its
    qc_report.csv row alone (no audio needed)."""
    n = int(round(CLIP_S * fs))
    gain_db = hs.gain_profile_db(n, fs, float(row["start_gain_db"]), float(row["end_gain_db"]),
                                 float(row["ramp_start_s"]), float(row["ramp_len_s"]))
    return float(row["msg_db"]) - gain_db


def states_for_clip(row: dict, fs: int = FS,
                    thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    """0=stable ... 3=howling per-sample state sequence for one clip."""
    return to_states(margin_curve(row, fs), thresholds_db)


def gain_curve(row: dict, fs: int = FS) -> np.ndarray:
    """Per-sample applied gain (dB) for one HSI clip -- the agent's OWN
    control signal, known exactly in real time, unlike margin (which also
    needs the room's unknown msg_db)."""
    n = int(round(CLIP_S * fs))
    return hs.gain_profile_db(n, fs, float(row["start_gain_db"]), float(row["end_gain_db"]),
                              float(row["ramp_start_s"]), float(row["ramp_len_s"]))


def onset_time_s(row: dict, thresholds_db=DEFAULT_THRESHOLDS_DB) -> float | None:
    """First time this clip's margin curve reaches the 'howling' state, or
    None if it never does (shouldn't happen for status == 'ok' clips)."""
    states = states_for_clip(row, thresholds_db=thresholds_db)
    idx = np.nonzero(states == len(STATE_NAMES) - 1)[0]
    return float(idx[0] / FS) if len(idx) else None


def decision_index(n: int) -> np.ndarray:
    """Sample index each decision is labelled at: the end of its feature frame
    (hsi_features.decision_ends), clipped to the last sample."""
    import hsi_features as feat
    return np.minimum(feat.decision_ends(n), n - 1)


def decision_states(row: dict, thresholds_db=DEFAULT_THRESHOLDS_DB) -> np.ndarray:
    """True hidden state at every decision step (no intervention)."""
    margin = margin_curve(row)
    return to_states(margin[decision_index(len(margin))], thresholds_db)


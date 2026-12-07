"""Multi-input feature extraction for the stems (HCS) dataset, mirroring
hsi_features_window.py as closely as possible.

Each mic'd channel gets exactly hsi_features_window.FeatureExtractor,
completely UNCHANGED -- a channel's PAPR/PHPR/PNPR/IPMP/IMSD/slope mean the
same thing about the shared hidden state (hcs_pomdp.py) no matter how many
mics are open, so there is no new per-channel feature math here, only
plumbing: one FeatureExtractor per open mic, run in lockstep, packaged into
hcs_pomdp.MultiObs.

The one genuinely new feature is the cross-mic COUPLING term (only present
when there are 2 channels): each FeatureExtractor already tracks its own
causal best-candidate peak frequency (.peak_hz) every step as a side effect
of computing its 6 features, so the coupling feature is "free" -- just read
both extractors' peak_hz and compare. Defined as -|f1 - f2| so a LARGER
(less negative) value means the two channels' candidate howl peaks are
closer together in frequency, i.e. more likely to be the same shared room
mode -- a much stronger joint-instability signal than either channel's own
features alone (see hcs_pomdp.py's docstring for why)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hcs_ground_truth as gt  # noqa: E402
from hcs_pomdp import MultiObs  # noqa: E402
from hsi_features_window import FeatureWindow, load_mono  # noqa: E402


def coupling_feature(peak_hz_a: float, peak_hz_b: float) -> float:
    return -abs(float(peak_hz_a) - float(peak_hz_b))


class MultiChannelFeatureExtractor:
    """One hsi_features_window.FeatureExtractor PER mic'd channel, run in
    lockstep, bound to one FeatureWindow cfg and a fixed channel count for
    this clip (1 or 2)."""

    def __init__(self, cfg: FeatureWindow, n_channels: int):
        if n_channels not in (1, 2):
            raise ValueError(f"expected 1 or 2 mic'd channels, got {n_channels}")
        self.cfg = cfg
        self.n_channels = n_channels
        self.extractors = [cfg.extractor() for _ in range(n_channels)]

    def step(self, ys: list[np.ndarray], e: int) -> MultiObs:
        """ys: the clip's audio-so-far for each mic'd channel, same (y, e)
        convention as hsi_features_window.FeatureExtractor.step."""
        channels = [ex.step(y, e) for ex, y in zip(self.extractors, ys)]
        coupling = None
        if self.n_channels == 2:
            coupling = coupling_feature(self.extractors[0].peak_hz, self.extractors[1].peak_hz)
        return MultiObs(channels=channels, coupling=coupling)


def extract_features(cfg: FeatureWindow, ys: list[np.ndarray]) -> list[MultiObs]:
    """ys: one full-clip audio array per mic'd channel (all the same
    length). Mirrors FeatureWindow.extract_features for the multi-channel
    case."""
    n = len(ys[0])
    assert all(len(y) == n for y in ys), "mic'd channels must be the same length"
    ex = MultiChannelFeatureExtractor(cfg, len(ys))
    return [ex.step(ys, e) for e in cfg.decision_ends(n)]


def extract_features_for_clip(hcs_root: Path, row: dict, cfg: FeatureWindow) -> list[MultiObs]:
    """Loads whichever stem file(s) are mic'd for this clip (hcs_ground_truth.
    mic_stems_for_clip) and extracts multi-channel features over the whole
    clip. Mirrors FeatureWindow.extract_features_for_clip."""
    mic_stems = gt.mic_stems_for_clip(hcs_root, row)
    folder = "Music" if row["status"] == "ok" else "Rejected"
    clip_dir = hcs_root / folder / row["clip"]
    ys = [load_mono(clip_dir / stem) for stem in mic_stems]
    return extract_features(cfg, ys)

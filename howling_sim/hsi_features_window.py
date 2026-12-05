"""Parameterised version of hsi_features.py / hsi_features_w75.py: instead of
one hardcoded window size, `FeatureWindow(frame_ms)` builds a self-contained
config object for ANY non-overlapping frame/hop size (frame_ms == hop_ms),
so a range of window sizes can be swept without a new hardcoded module file
per size (see sweep_window_sizes.py).

Same six peak-analysis features and formulas as hsi_features.py throughout;
only the frame/hop length changes.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
import howling_sim as hs  # noqa: E402

FS = hs.FS
HIST_FRAMES = 16
N_CAND = 5
F_MIN_HZ, F_MAX_HZ = hs.F_MIN_HZ, hs.F_MAX_HZ
HARMONIC_RATIOS = (0.5, 1.5, 2.0, 3.0)
NEIGHBOUR_BINS = (3, 8)
MIN_HARMONIC_SEP_BINS = 3
PHPR_CAP_DB = 60.0
EPS = 1e-12
FEATURE_NAMES = ["papr", "phpr", "pnpr", "ipmp", "imsd", "slope"]


def load_mono(path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == FS, f"{path}: expected {FS} Hz, got {sr}"
    if x.dtype.kind in "iu":
        x = x.astype(float) / 32768.0
    return x.astype(float)


def papr(power: np.ndarray, k: int) -> float:
    return float(10 * np.log10(power[k] / (power.mean() + EPS) + EPS))


def phpr(power: np.ndarray, k: int) -> float:
    vals = []
    for m in HARMONIC_RATIOS:
        j = int(round(m * k))
        if abs(j - k) < MIN_HARMONIC_SEP_BINS or j < 1 or j > len(power) - 2:
            continue
        vals.append(10 * np.log10(power[k] / (power[j - 1:j + 2].max() + EPS) + EPS))
    return float(min(vals)) if vals else PHPR_CAP_DB


def pnpr(power: np.ndarray, k: int) -> float:
    lo, hi = NEIGHBOUR_BINS
    idx = np.r_[k - hi:k - lo + 1, k + lo:k + hi + 1]
    idx = idx[(idx >= 0) & (idx < len(power))]
    return float(10 * np.log10(power[k] / (power[idx].mean() + EPS) + EPS))


class FeatureWindow:
    """A frame/hop config. hop_ms defaults to frame_ms (back-to-back, no
    overlap, no gap -- the original "bigger windows" experiment). Passing a
    larger hop_ms than frame_ms adds a GAP: each decision still looks at the
    most recent frame_ms of audio ending exactly at that decision instant
    (never stale), but decisions happen hop_ms apart, so the stretch of
    audio between one frame's end and the next frame's start (hop_ms -
    frame_ms) is never examined by either frame. Passing a smaller hop_ms
    gives overlap (like the very original hsi_features.py, 64ms frame /
    16ms hop)."""

    def __init__(self, frame_ms: float, hop_ms: float | None = None):
        self.FRAME_MS = float(frame_ms)
        self.HOP_MS = float(hop_ms) if hop_ms is not None else float(frame_ms)
        self.GAP_MS = self.HOP_MS - self.FRAME_MS   # >0: gap, 0: back-to-back, <0: overlap
        self.FRAME_N = int(round(self.FRAME_MS * FS / 1000))
        self.HOP_N = int(round(self.HOP_MS * FS / 1000))
        self._K_MIN = int(np.ceil(F_MIN_HZ * self.FRAME_N / FS))
        self._K_MAX = int(np.floor(F_MAX_HZ * self.FRAME_N / FS))

    def __repr__(self):
        return f"FeatureWindow(frame={self.FRAME_MS:g}ms, hop={self.HOP_MS:g}ms, gap={self.GAP_MS:g}ms)"

    def decision_ends(self, n_samples: int) -> np.ndarray:
        return np.arange(self.FRAME_N, n_samples + 1, self.HOP_N)

    def candidate_peaks(self, power: np.ndarray) -> np.ndarray:
        p = power[self._K_MIN - 1:self._K_MAX + 2]
        is_max = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])
        ks = np.nonzero(is_max)[0] + self._K_MIN
        if len(ks) == 0:
            return np.array([int(np.argmax(power[self._K_MIN:self._K_MAX + 1])) + self._K_MIN])
        return ks[np.argsort(power[ks])[::-1][:N_CAND]]

    def extractor(self) -> "FeatureExtractor":
        return FeatureExtractor(self)

    def extract_features(self, y: np.ndarray) -> np.ndarray:
        ex = self.extractor()
        return np.array([ex.step(y, e) for e in self.decision_ends(len(y))])

    def extract_features_for_clip(self, wav_path) -> np.ndarray:
        return self.extract_features(load_mono(wav_path))


class FeatureExtractor:
    """Causal per-decision observation vector (FEATURE_NAMES order), bound
    to one FeatureWindow config."""

    def __init__(self, cfg: FeatureWindow):
        self.cfg = cfg
        self.peak_hz = None
        self.win = np.hanning(cfg.FRAME_N)
        self.cands: deque[np.ndarray] = deque(maxlen=HIST_FRAMES)
        self.db: deque[np.ndarray] = deque(maxlen=HIST_FRAMES)

    def _ipmp(self, k: int) -> float:
        hits = sum(bool(np.any(np.abs(c - k) <= 1)) for c in self.cands)
        return hits / HIST_FRAMES

    def _track(self, k: int) -> np.ndarray:
        return np.array([d[k - 1:k + 2].max() for d in self.db])

    def step(self, y: np.ndarray, e: int) -> np.ndarray:
        cfg = self.cfg
        frame = y[e - cfg.FRAME_N:e]
        power = np.abs(np.fft.rfft(frame * self.win)) ** 2
        cands = cfg.candidate_peaks(power)
        self.cands.append(cands)
        self.db.append(10 * np.log10(power + EPS))

        persist = np.array([self._ipmp(k) for k in cands])
        best = np.lexsort((-power[cands], -persist))[0]
        k = int(cands[best])
        self.peak_hz = k * FS / cfg.FRAME_N

        track = self._track(k)
        q = len(track)
        if q >= 3:
            lags = np.arange(1, q)
            slopes = (track[-1] - track[-1 - lags]) / lags
            imsd = float(np.mean(np.abs(slopes - slopes[-1])))
            t = np.arange(q) * cfg.HOP_MS / 1000
            tm = t - t.mean()
            slope = float((tm * track).sum() / (tm ** 2).sum())
        else:
            imsd, slope = 0.0, 0.0
        return np.array([papr(power, k), phpr(power, k), pnpr(power, k),
                         persist[best], imsd, slope])

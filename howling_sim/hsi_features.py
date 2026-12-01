"""Audio-only observation features for the single-instrument POMDP.

Classic howling-detection criteria, computed causally once per decision step
at the most howl-like spectral peak:

  papr   Peak-to-Average Power Ratio (dB): peak bin power over the mean power
         of the frame. A howl is one dominant tone.
  phpr   Peak-to-Harmonic Power Ratio (dB): the lowest of peak power over the
         power at 1/2, 3/2, 2 and 3 times the peak frequency. A howl is a
         near-pure sine; instrument notes carry harmonics.
  pnpr   Peak-to-Neighbouring Power Ratio (dB): peak power over the mean
         power 3..8 bins either side (outside the Hann main lobe). A howl is
         narrower than any instrument partial.
  ipmp   Interframe Peak Magnitude Persistence: share of the last HIST_FRAMES
         frames in which this bin (+/-1) was among the candidate peaks.
         A howl stays at one frequency; notes and drums move.
  imsd   Interframe Magnitude Slope Deviation (dB/frame): mean absolute
         difference between the dB slope over the full history and the
         slopes over shorter lags. Exponential growth is a straight line in
         dB, so all slopes agree and imsd is near 0.
  slope  dB/s least-squares slope of the peak bin over the history:
         positive while a howl builds, near 0 for a held note.

papr, phpr, pnpr, ipmp and imsd follow the definitions surveyed in
T. van Waterschoot and M. Moonen, "Fifty years of acoustic feedback control:
state of the art and future challenges", Proc. IEEE 99(2), 2011. Written from
the published definitions (no code copied); parameter values are ours.

Peak choice: the N_CAND largest local maxima in [F_MIN_HZ, F_MAX_HZ]; the
one with the highest ipmp (ties: highest power) supplies the features.

Decision clock: HOP_MS is THE time step of the whole POMDP. The frame ending
at sample e uses only y[e - FRAME_N:e]; the transition matrix, the
observation-model labels and the live controller all step on decision_ends.
One FeatureExtractor is used both offline (extract_features) and live
(hsi_live.py), so training and deployment see identical numbers. HOP_N must
not exceed the shortest mixer delay (the live simulator acts once per block,
and blocks cannot be longer than the delay).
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
FRAME_MS = 64.0          # 1024 samples: 15.6 Hz bins, enough to separate a howl from a partial
HOP_MS = 16.0            # decision clock
FRAME_N = int(round(FRAME_MS * FS / 1000))
HOP_N = int(round(HOP_MS * FS / 1000))
HIST_FRAMES = 16         # 256 ms of history for ipmp / imsd / slope
N_CAND = 5
F_MIN_HZ, F_MAX_HZ = hs.F_MIN_HZ, hs.F_MAX_HZ
HARMONIC_RATIOS = (0.5, 1.5, 2.0, 3.0)
NEIGHBOUR_BINS = (3, 8)  # inclusive offset range either side for pnpr
MIN_HARMONIC_SEP_BINS = 3
PHPR_CAP_DB = 60.0       # value when no harmonic position is inside the band
EPS = 1e-12

FEATURE_NAMES = ["papr", "phpr", "pnpr", "ipmp", "imsd", "slope"]

_K_MIN = int(np.ceil(F_MIN_HZ * FRAME_N / FS))
_K_MAX = int(np.floor(F_MAX_HZ * FRAME_N / FS))


def load_mono(path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == FS, f"{path}: expected {FS} Hz, got {sr}"
    if x.dtype.kind in "iu":
        x = x.astype(float) / 32768.0
    return x.astype(float)


def decision_ends(n_samples: int) -> np.ndarray:
    """Sample indices (exclusive frame ends) at which the agent observes and
    acts: every HOP_N samples once a full frame is available."""
    return np.arange(FRAME_N, n_samples + 1, HOP_N)


def candidate_peaks(power: np.ndarray) -> np.ndarray:
    """Up to N_CAND largest local maxima inside the analysis band."""
    p = power[_K_MIN - 1:_K_MAX + 2]
    is_max = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])
    ks = np.nonzero(is_max)[0] + _K_MIN
    if len(ks) == 0:
        return np.array([int(np.argmax(power[_K_MIN:_K_MAX + 1])) + _K_MIN])
    return ks[np.argsort(power[ks])[::-1][:N_CAND]]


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


class FeatureExtractor:
    """Causal per-decision observation vector (FEATURE_NAMES order)."""

    def __init__(self):
        self.peak_hz = None
        self.win = np.hanning(FRAME_N)
        self.cands: deque[np.ndarray] = deque(maxlen=HIST_FRAMES)
        self.db: deque[np.ndarray] = deque(maxlen=HIST_FRAMES)

    def _ipmp(self, k: int) -> float:
        hits = sum(bool(np.any(np.abs(c - k) <= 1)) for c in self.cands)
        return hits / HIST_FRAMES

    def _track(self, k: int) -> np.ndarray:
        """dB level of bin k (max over k +/- 1, tolerating drift), oldest first."""
        return np.array([d[k - 1:k + 2].max() for d in self.db])

    def step(self, y: np.ndarray, e: int) -> np.ndarray:
        frame = y[e - FRAME_N:e]
        power = np.abs(np.fft.rfft(frame * self.win)) ** 2
        cands = candidate_peaks(power)
        self.cands.append(cands)
        self.db.append(10 * np.log10(power + EPS))

        persist = np.array([self._ipmp(k) for k in cands])
        best = np.lexsort((-power[cands], -persist))[0]
        k = int(cands[best])
        self.peak_hz = k * FS / FRAME_N      # frequency a notch action would target

        track = self._track(k)
        q = len(track)
        if q >= 3:
            lags = np.arange(1, q)
            slopes = (track[-1] - track[-1 - lags]) / lags        # dB per frame
            imsd = float(np.mean(np.abs(slopes - slopes[-1])))
            t = np.arange(q) * HOP_MS / 1000
            tm = t - t.mean()
            slope = float((tm * track).sum() / (tm ** 2).sum())
        else:
            imsd, slope = 0.0, 0.0
        return np.array([papr(power, k), phpr(power, k), pnpr(power, k),
                         persist[best], imsd, slope])


def extract_features(y: np.ndarray) -> np.ndarray:
    """Offline observations on the decision clock: (n_decisions, 6)."""
    ex = FeatureExtractor()
    return np.array([ex.step(y, e) for e in decision_ends(len(y))])


def extract_features_for_clip(wav_path) -> np.ndarray:
    return extract_features(load_mono(wav_path))

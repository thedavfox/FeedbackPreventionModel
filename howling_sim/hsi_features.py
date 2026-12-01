"""Per-frame observation features for the single-instrument POMDP.

Three features:

1. howl_score -- a tonal-peak-prominence feature (how far the single
   loudest frequency bin sticks up above the rest of the spectrum, in dB).
   The standard building block of real-time howling detectors: a true howl
   is far more tonal/peaky than music or speech. Problem found in practice:
   an ordinary percussive transient produces the same kind of instantaneous
   spectral peak, so a snapshot of this alone (or a peak-hold/persistence
   gate on it) can't tell "a real resonance building" from "a normal
   musical note" -- see the conversation with David.

2. loop_score -- self-similarity of the frame with a delayed copy of
   itself, at lags spanning the simulator's randomised mixer/speaker delay
   range (DELAY_MS_RANGE in generate_single_instrument_dataset.py). This
   directly targets the "loop" character of feedback: x(t) correlates with
   x(t - delay) by construction of the closed loop, whereas ordinary source
   audio generally doesn't.

3. howl_growth_rate -- the actual mathematical signature of instability:
   exponential growth in one narrowband bin's magnitude over several
   consecutive frames, not just an elevated snapshot. Computed as a
   least-squares slope (dB/second) of magnitude vs. time, at THIS frame's
   dominant bin specifically, over a rolling window (GROWTH_WINDOW_S).
   First version of this took the max slope over ALL ~257 bins, which
   turned out to be a bug, not a feature: on pure random noise alone, maxing
   over that many independent noisy slope estimates gives a mean of ~45
   dB/s (confirmed empirically), drowning out any real signal -- a classic
   multiple-comparisons/order-statistics artifact. Pinning the slope to a
   single, specific bin (the current peak) removes that bias (~0 mean on
   pure noise) while still targeting a building resonance: a percussive
   transient's peak bin jumps around frame to frame, so its own slope
   series stays short/noisy; a real resonance keeps the SAME bin loud, so
   its slope reflects genuine, sustained growth.

Frame length/hop (FRAME_MS/HOP_MS) are globals here for the same reason as
the dataset generator's globals: no strong reason to prefer 32/16 ms other
than a reasonable real-time decision rate (~60 decisions/s); revisit if the
POMDP's belief update turns out too noisy or too slow.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
import howling_sim as hs  # noqa: E402
from generate_single_instrument_dataset import DELAY_MS_RANGE  # noqa: E402

FS = hs.FS
FRAME_MS = 32.0
HOP_MS = 16.0
FRAME_N = int(round(FRAME_MS * FS / 1000))
HOP_N = int(round(HOP_MS * FS / 1000))
GROWTH_WINDOW_S = 0.4   # rolling window the per-bin growth-rate slope is fit over

# Autocorrelation lag range for loop_score, derived from the generator's own
# randomised delay range so the feature always covers the true loop delay.
_LAG_MIN_N = int(round(DELAY_MS_RANGE[0] * FS / 1000))
_LAG_MAX_N = int(round(DELAY_MS_RANGE[1] * FS / 1000)) + 1
_GROWTH_WINDOW_FRAMES = max(3, int(round(GROWTH_WINDOW_S * 1000 / HOP_MS)))


def load_mono(path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == FS, f"{path}: expected {FS} Hz, got {sr}"
    if x.dtype.kind in "iu":
        x = x.astype(float) / 32768.0
    return x.astype(float)


def frame_starts(n_samples: int) -> np.ndarray:
    return np.arange(0, n_samples - FRAME_N, HOP_N)


def frame_times_s(n_samples: int) -> np.ndarray:
    return frame_starts(n_samples) / FS + FRAME_MS / 2000.0  # frame-centre time


def magnitude_db(frame: np.ndarray, win: np.ndarray) -> np.ndarray:
    """Full per-bin magnitude spectrum in dB, shared by howl_score and the
    growth-rate tracker so the FFT is only computed once per frame."""
    mag = np.abs(np.fft.rfft(frame * win))
    return 20 * np.log10(mag + 1e-12)


def spectral_stats(frame: np.ndarray, win: np.ndarray) -> tuple[float, np.ndarray]:
    """Returns (howl_score, mag_db) -- mag_db is the full spectrum, reused
    by the growth-rate tracker."""
    mag_db = magnitude_db(frame, win)
    peak_db = mag_db.max()
    med_db = np.median(mag_db)
    return float(peak_db - med_db), mag_db


def howl_score(frame: np.ndarray, win: np.ndarray) -> float:
    """dB by which the loudest spectral bin exceeds the median bin."""
    return spectral_stats(frame, win)[0]


def loop_score(frame: np.ndarray) -> float:
    """Max normalised autocorrelation over the simulator's delay range --
    high when this frame looks like a delayed copy of itself. Autocorrelation
    is computed once per frame via FFT, then sliced to the delay range."""
    f = frame - frame.mean()
    n = len(f)
    denom = np.sum(f ** 2) + 1e-12
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(f, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    lo, hi = min(_LAG_MIN_N, n - 1), min(_LAG_MAX_N, n)
    if lo >= hi:
        return 0.0
    return float(ac[lo:hi].max() / denom)


def growth_rate_from_spectrogram(mag_db: np.ndarray, hop_s: float,
                                 window_frames: int = _GROWTH_WINDOW_FRAMES) -> np.ndarray:
    """Offline/causal: per-frame least-squares slope (dB/s) of magnitude vs.
    time, at THIS frame's own dominant bin, over a trailing window."""
    n_frames = mag_db.shape[0]
    peak_bin = mag_db.argmax(axis=1)
    t = (np.arange(window_frames) - (window_frames - 1)) * hop_s   # <= 0, most recent = 0
    t -= t.mean()
    St = np.sum(t ** 2)
    out = np.zeros(n_frames)
    for i in range(window_frames - 1, n_frames):
        series = mag_db[i - window_frames + 1:i + 1, peak_bin[i]]   # (window_frames,)
        out[i] = (t * series).sum() / St
    return out


class GrowthTracker:
    """Online/causal version of growth_rate_from_spectrogram, for use
    inside a live, block-by-block simulation (see hsi_live.py) -- fits the
    slope at the current peak bin using actual elapsed times rather than
    assuming a fixed hop, since the live simulator's decision cadence isn't
    a fixed hop."""

    def __init__(self, window_s: float = GROWTH_WINDOW_S):
        self.window_s = window_s
        self.history: deque[tuple[float, np.ndarray]] = deque()

    def update(self, t: float, mag_db: np.ndarray) -> float:
        self.history.append((t, mag_db))
        while self.history and self.history[0][0] < t - self.window_s:
            self.history.popleft()
        if len(self.history) < 3:
            return 0.0
        peak_bin = int(mag_db.argmax())
        ts = np.array([h[0] for h in self.history])
        ys = np.array([h[1][peak_bin] for h in self.history])
        tm = ts - ts.mean()
        St = np.sum(tm ** 2)
        if St <= 0:
            return 0.0
        return float((tm * ys).sum() / St)


def extract_features(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (times_s, howl_score, loop_score, howl_growth_rate), one
    value per frame."""
    starts = frame_starts(len(y))
    win = np.hanning(FRAME_N)
    howl = np.empty(len(starts))
    loop = np.empty(len(starts))
    mag_db = None
    for i, s in enumerate(starts):
        frame = y[s:s + FRAME_N]
        howl[i], frame_mag_db = spectral_stats(frame, win)
        loop[i] = loop_score(frame)
        if mag_db is None:
            mag_db = np.empty((len(starts), len(frame_mag_db)))
        mag_db[i] = frame_mag_db
    growth = growth_rate_from_spectrogram(mag_db, HOP_MS / 1000)
    return frame_times_s(len(y)), howl, loop, growth


def extract_features_for_clip(wav_path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return extract_features(load_mono(wav_path))

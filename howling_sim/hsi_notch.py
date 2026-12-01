"""Notch-filter action for the feedback POMDP (docs/plan_audio_only.md, change 2).

Instead of cutting the whole channel, a NOTCH action puts a narrow cut at the
frequency of the detected peak, as real feedback suppressors do. Each notch
is a second-order peaking EQ section (the standard "Audio EQ Cookbook"
peaking-filter formulas, R. Bristow-Johnson), applied inside the loop between
the mixer gain and the loudspeaker (howling_sim.simulate_loop's filt hook).

  * new notch: NOTCH_DEPTH_DB deep, bandwidth max(f / Q, MIN_BW_HZ)
  * a detection inside an existing notch's bandwidth deepens that notch by
    NOTCH_DEPTH_DB, down to MAX_DEPTH_DB
  * at most MAX_NOTCHES; when full, the shallowest notch goes (oldest first
    among equals), so a notch confirmed by repeat detections survives false
    alarms
  * no release: notches stay until the clip ends
Cost: charged by the music loudness the notches remove (hsi_audible,
hsi_live._audible_score), the same way as a broadband cut.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

import howling_sim as hs

FS = hs.FS
NOTCH_DEPTH_DB = 10.0
MAX_DEPTH_DB = 30.0
MAX_NOTCHES = 8
Q = 30.0
MIN_BW_HZ = 40.0


def bandwidth_hz(f_hz: float) -> float:
    return max(f_hz / Q, MIN_BW_HZ)


def peaking_sos(f_hz: float, gain_db: float, bw_hz: float, fs: int = FS) -> np.ndarray:
    """One peaking-EQ biquad as a (1, 6) second-order section."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f_hz / fs
    alpha = np.sin(w0) / (2 * (f_hz / bw_hz))
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return np.r_[b / a[0], a / a[0]][None, :]


class NotchBank:
    """Stateful cascade of notches; process() is called once per block."""

    def __init__(self):
        self.notches: list[list[float]] = []      # [freq_hz, depth_db], oldest first
        self._sos = np.zeros((0, 6))
        self._zi = np.zeros((0, 2))

    def add(self, f_hz: float):
        for i, (f0, depth) in enumerate(self.notches):
            if abs(f_hz - f0) <= bandwidth_hz(f0) / 2:
                self.notches[i][1] = min(depth + NOTCH_DEPTH_DB, MAX_DEPTH_DB)
                self._rebuild(keep_state=True)
                return
        if len(self.notches) == MAX_NOTCHES:
            i = min(range(len(self.notches)), key=lambda j: (self.notches[j][1], j))
            self.notches.pop(i)
            self._zi = np.delete(self._zi, i, axis=0)
        self.notches.append([float(f_hz), NOTCH_DEPTH_DB])
        self._zi = np.vstack([self._zi, np.zeros((1, 2))])
        self._rebuild(keep_state=True)

    def _rebuild(self, keep_state: bool):
        self._sos = np.vstack([peaking_sos(f, -d, bandwidth_hz(f)) for f, d in self.notches]) \
            if self.notches else np.zeros((0, 6))
        if not keep_state:
            self._zi = np.zeros((len(self.notches), 2))

    def sos(self) -> np.ndarray:
        return self._sos

    def depth_total_db(self) -> float:
        return float(sum(d for _, d in self.notches))

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.notches:
            return x
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        return y

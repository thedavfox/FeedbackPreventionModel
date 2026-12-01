"""Shared pytest fixtures."""

import numpy as np
import pytest
from scipy.io import wavfile

import howling_sim as hs

FS = hs.FS


@pytest.fixture
def hsi_clip(tmp_path):
    rng = np.random.default_rng(2)
    (tmp_path / "AIRs").mkdir()
    wavfile.write(tmp_path / "AIRs" / "AIR_001.wav", FS,
                  hs.make_synthetic_air(rng).astype(np.float32))
    t = np.arange(14 * FS) / FS
    src = (0.2 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 2 * t))
           + 0.05 * rng.standard_normal(len(t)))
    src_path = tmp_path / "src.wav"
    wavfile.write(src_path, FS, src.astype(np.float32))
    row = {"clip": "single_00100101", "crop_start_s": "1.00", "delay_ms": "25.00",
           "msg_db": "10.00", "start_gain_db": "4.0", "end_gain_db": "11.5",
           "ramp_start_s": "4.00", "ramp_len_s": "2.00", "status": "ok"}
    return row, tmp_path, str(src_path)

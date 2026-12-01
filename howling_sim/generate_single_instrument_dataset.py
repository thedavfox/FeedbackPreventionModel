"""Generate the single-instrument self-loop dataset (status-doc Dataset 1).

One instrument track at a time is run through the same closed mic/speaker/
room feedback loop as the HCB thesis-recipe dataset (see
generate_dataset.py / howling_sim.py), starting at a random time within the
source file instead of a fixed offset.

Unlike HCB (and the first version of this script), three things that control
how a howl actually behaves are now randomised PER CLIP instead of held at
one fixed value for the whole dataset, because real venues vary a lot on all
three axes:
  * speaker/mixer round-trip delay (DELAY_MS_RANGE)
  * how far gain overshoots the stability margin (END_MARGIN_DB_RANGE) --
    this is the main thing that controls how FAST a howl builds once it
    starts (small overshoot = slow creep, large overshoot = fast runaway)
  * how long the gain ramp itself takes (RAMP_LEN_S_RANGE)
  * the stability limit MSG (MSG_DB_RANGE) and, independently, how far
    below it the clip starts (START_BELOW_MSG_DB_RANGE)
The onset time within the clip is then drawn to fit whatever ramp length was
sampled, so it also varies clip-to-clip.

Input audio: by default this reads the 20 s instrument-stem snippets already
checked into Howling_Corrupted_Stems_HCS/Sources/<beat>/*.wav. Those are
pre-cropped from longer Logic exports that are NOT in this repo (see
../.gitignore: stems_raw/) so "random start time in its file" currently means
a random crop *within the available 20 s snippet*, not within the original
multi-minute track.

If/when the full-length raw stems become available (stems_raw/, see
howling_sim/README.md), only the three globals in the "SOURCE AUDIO" block
below need to change -- everything downstream (crop logic, loop simulation,
QC, train/test split) is written against SOURCE_AUDIO_S and does not assume
20 s snippets.

Output layout (mirrors Howling_Corrupted_Beats_HCB/):
    <out>/Music/single_SSAAACC.wav + .csv   kept clips (SS=source, AAA=AIR, CC=crop)
    <out>/Rejected/...                       clips failing automatic QC
    <out>/AIRs/AIR_AAA.wav                   raw feedback paths (NOT MSG-normalised --
                                              normalisation now depends on the per-clip
                                              delay, so it's applied at simulation time)
    <out>/Sources/instr_SS.wav               clean source snippet used (RMS-normalised)
    <out>/sources.csv                        instr_SS -> original stem file, beat, split
    <out>/qc_report.csv                      per-clip QC numbers incl. the randomised
                                              delay/overshoot/ramp/onset values

Usage:
    ../.venv/bin/python generate_single_instrument_dataset.py \
        --stems-glob "../Howling_Corrupted_Stems_HCS/Sources/*/*.wav" \
        --out ../Howling_Corrupted_SingleInstrument_HSI
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import howling_sim as hs  # noqa: E402

FS = hs.FS

# --------------------------------------------------------------- SOURCE AUDIO
# Change these three when longer raw stems (stems_raw/) are available instead
# of the 20 s HCS snippets. Nothing else in this file needs to change.
SOURCE_AUDIO_S = 20.0     # length of each file matched by --stems-glob
CLIP_S = 12.0              # loop window length fed through the simulator (<= SOURCE_AUDIO_S)
MIN_CROP_START_S = 0.0     # earliest allowed crop start within a source file

# ------------------------------------------------------------------- DATASET
N_CROPS_PER_SOURCE = 3    # random-start-time crops drawn per instrument file
N_AIRS = 8                # synthetic feedback paths (rooms) each crop is run through
TEST_FRACTION = 0.2       # fraction of *source files* (not clips) held out for test
SEED = 238

# ------------------------------------------------------- RANDOMISED PER CLIP
DELAY_MS_RANGE = (20.0, 30.0)       # speaker/mixer round-trip latency
END_MARGIN_DB_RANGE = (0.2, 3.0)    # end gain = MSG + this; controls build speed
RAMP_LEN_S_RANGE = (0.5, 3.0)       # gain-ramp duration; also controls build speed
PRE_RAMP_MARGIN_S = 3.0             # min flat low-gain time before ramp starts
POST_RAMP_MARGIN_S = 3.0            # min flat high-gain time after ramp ends (for QC)
MSG_DB_RANGE = (6.0, 14.0)          # per-clip stability limit (a fixed MSG would make
                                     # "cut when known gain exceeds MSG" a perfect, audio-free
                                     # detector)
START_BELOW_MSG_DB_RANGE = (4.0, 10.0)  # per-clip start gain = MSG - this, drawn independently
                                     # of MSG. A fixed 6 dB gap meant the first known-gain
                                     # reading revealed MSG exactly (MSG = start gain + 6).
                                     # Lower bound > 3 dB so every clip starts 'stable'.

# ------------------------------------------------------------------ LOOP / QC
MIN_RISE_DB = 10.0
PRE_WINDOW = (1.0, 2.0)   # safe for all t_start (t_start >= PRE_RAMP_MARGIN_S)


def write_int16(path, y):
    wavfile.write(path, FS, (np.clip(y, -1, 32767 / 32768) * 32768).astype(np.int16))


def load_mono_16k(path: str) -> np.ndarray:
    sr, x = wavfile.read(path)
    if sr != FS:
        raise ValueError(f"{path}: expected {FS} Hz, got {sr} Hz")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(float)


def pick_random_crop(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float] | None:
    """Random CLIP_S-long window starting within [MIN_CROP_START_S, len(x)/FS - CLIP_S]."""
    n = int(round(CLIP_S * FS))
    if len(x) < n:
        return None
    max_start = len(x) - n
    min_start = min(int(MIN_CROP_START_S * FS), max_start)
    start = int(rng.integers(min_start, max_start + 1))
    seg = x[start:start + n]
    if np.sqrt(np.mean(seg ** 2)) < 1e-3:   # near-silent crop, redraw not worth it here
        return None
    return seg, start / FS


def sample_ramp_params(rng: np.random.Generator) -> tuple[float, float, float]:
    """Draw (delay_s, ramp_len_s, t_start_s) that fit inside CLIP_S."""
    delay_ms = rng.uniform(*DELAY_MS_RANGE)
    max_ramp = CLIP_S - PRE_RAMP_MARGIN_S - POST_RAMP_MARGIN_S
    ramp_len = min(rng.uniform(*RAMP_LEN_S_RANGE), max_ramp)
    t_start = rng.uniform(PRE_RAMP_MARGIN_S, CLIP_S - ramp_len - POST_RAMP_MARGIN_S)
    return delay_ms / 1000.0, ramp_len, t_start


def sample_levels(rng: np.random.Generator) -> tuple[float, float, float]:
    """Draw (msg_db, start_below_msg_db, end_margin_db) independently, so the
    start gain (msg - start_below) carries little information about msg."""
    msg_db = rng.uniform(*MSG_DB_RANGE)
    start_below = rng.uniform(*START_BELOW_MSG_DB_RANGE)
    end_margin = rng.uniform(*END_MARGIN_DB_RANGE)
    return msg_db, start_below, end_margin


def qc(y, freq_hz, t_start, ramp_len):
    n = 4096
    win = np.hanning(n)
    k = int(round(freq_hz * n / FS))
    end_window = (t_start + ramp_len + 1.0, CLIP_S)

    def spec(a, b):
        frames = [np.abs(np.fft.rfft(y[i:i + n] * win))
                  for i in range(int(a * FS), int(b * FS) - n, n // 2)]
        return np.mean(frames, axis=0)

    pre, end = spec(*PRE_WINDOW), spec(*end_window)
    rise = 20 * np.log10(end[k - 2:k + 3].max() / (pre[k - 2:k + 3].max() + 1e-12))
    peak_hz = np.argmax(end[3:]) * FS / n + 3 * FS / n
    return float(rise), float(peak_hz), abs(peak_hz - freq_hz) <= 3 * FS / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems-glob", default="../Howling_Corrupted_Stems_HCS/Sources/*/*.wav",
                     help="glob matching one-instrument-per-file audio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-airs", type=int, default=N_AIRS)
    ap.add_argument("--n-crops", type=int, default=N_CROPS_PER_SOURCE)
    ap.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    for sub in ("Music", "Rejected", "AIRs", "Sources"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Feedback paths (rooms). Kept RAW (not MSG-normalised) because the MSG
    # normalisation depends on the delay, and delay is now per-clip.
    airs = []
    for a in range(1, args.n_airs + 1):
        F = hs.make_synthetic_air(rng)
        name = f"AIR_{a:03d}.wav"
        wavfile.write(os.path.join(args.out, "AIRs", name), FS, F.astype(np.float32))
        airs.append((name, F))

    # Sources: one file per instrument stem
    stem_paths = sorted(glob.glob(args.stems_glob))
    if not stem_paths:
        raise SystemExit(f"no files matched {args.stems_glob!r}")

    # Train/test split by source FILE, decided before any crops are drawn
    order = rng.permutation(len(stem_paths))
    n_test = max(1, int(round(len(stem_paths) * args.test_fraction)))
    test_idx = set(order[:n_test].tolist())

    with open(os.path.join(args.out, "sources.csv"), "w", newline="") as fs_csv, \
         open(os.path.join(args.out, "qc_report.csv"), "w", newline="") as qc_csv:
        src_w = csv.writer(fs_csv)
        src_w.writerow(["source", "original_file", "beat", "split"])
        qc_w = csv.writer(qc_csv)
        qc_w.writerow(["clip", "crop_start_s", "delay_ms", "msg_db", "start_gain_db", "end_gain_db",
                       "ramp_start_s", "ramp_len_s", "msg_freq_hz", "howl_rise_db",
                       "end_peak_hz", "loudspeaker_clip_frac", "status"])

        for s_idx, path in enumerate(stem_paths, start=1):
            split = "test" if (s_idx - 1) in test_idx else "train"
            beat = os.path.basename(os.path.dirname(path))
            src_name = f"instr_{s_idx:03d}.wav"
            x = load_mono_16k(path)
            src_w.writerow([src_name, path, beat, split])

            n_written = 0
            crop_attempt = 0
            while n_written < args.n_crops and crop_attempt < args.n_crops * 4:
                crop_attempt += 1
                crop_rng = np.random.default_rng([args.seed, s_idx, crop_attempt])
                got = pick_random_crop(x, crop_rng)
                if got is None:
                    continue
                seg, crop_start = got
                clean, _ = hs.prepare_source(seg, crop_rng)
                if n_written == 0:
                    write_int16(os.path.join(args.out, "Sources", src_name), clean)

                c_idx = n_written + 1
                for a_idx, (air_name, F_raw) in enumerate(airs, start=1):
                    clip_rng = np.random.default_rng([args.seed, s_idx, a_idx, c_idx])
                    delay_s, ramp_len, t_start = sample_ramp_params(clip_rng)
                    delay_samples = max(1, int(round(delay_s * FS)))
                    msg_db, start_below_db, end_margin_db = sample_levels(clip_rng)

                    F, info = hs.normalise_air_to_msg(F_raw, delay_samples, FS, msg_db)
                    start_db, end_db = msg_db - start_below_db, msg_db + end_margin_db
                    g = hs.db2lin(hs.gain_profile_db(len(seg), FS, start_db, end_db,
                                                     t_start, ramp_len))

                    noise_rng = np.random.default_rng([args.seed, s_idx, a_idx, c_idx, 1])
                    _, v = hs.prepare_source(seg, noise_rng)
                    out = hs.simulate_loop(v, F, g, delay_samples, clip=1.0)
                    rise, peak_hz, peak_ok = qc(out.y, info.freq_hz, t_start, ramp_len)
                    status = "ok" if rise >= MIN_RISE_DB and peak_ok else \
                             ("no_howl" if rise < MIN_RISE_DB else "wrong_peak")
                    folder = "Music" if status == "ok" else "Rejected"
                    clip = f"single_{s_idx:03d}{a_idx:03d}{c_idx:02d}"
                    write_int16(os.path.join(args.out, folder, clip + ".wav"), out.y)

                    header = ("Audio filename, AIR filename, Start gain, End gain, "
                              "Sampling frequency, Mixer latency ms, MSG dB, Start transition "
                              "time, Length transition time, Audio length, MSG frequency")
                    row = (f"{src_name}, {air_name}, {start_db:.2f}, {end_db:.2f}, {FS}, "
                           f"{delay_s * 1000:.2f}, {msg_db:.2f}, {t_start:.2f}, {ramp_len:.2f}, "
                           f"{CLIP_S:.0f}, {info.freq_hz:e}")
                    with open(os.path.join(args.out, folder, clip + ".csv"), "w") as f:
                        f.write(header + "\n" + row + "\n")

                    qc_w.writerow([clip, f"{crop_start:.2f}", f"{delay_s * 1000:.2f}",
                                   f"{msg_db:.2f}", f"{start_db:.2f}", f"{end_db:.2f}",
                                   f"{t_start:.2f}", f"{ramp_len:.2f}", f"{info.freq_hz:.1f}",
                                   f"{rise:.1f}", f"{peak_hz:.1f}",
                                   f"{np.mean(np.abs(out.u) >= 1):.3f}", status])
                    print(f"{clip}  {split:5s} {status:10s} rise {rise:5.1f} dB  "
                          f"delay {delay_s*1000:4.1f}ms  ramp {ramp_len:.2f}s @ t={t_start:.2f}s  "
                          f"peak {peak_hz:7.1f} / predicted {info.freq_hz:7.1f} Hz")
                n_written += 1


if __name__ == "__main__":
    main()

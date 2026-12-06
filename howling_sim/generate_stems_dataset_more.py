"""Add more rendered scenes to the existing Howling_Corrupted_Stems_HCS dataset,
using the SAME recipe shape as generate_single_instrument_dataset.py (status-doc
Dataset 1), instead of the original generate_stems_dataset.py's flat random
"--scenes-per-beat" count:

  * HSI treats each of the 49 files under Sources/<beat>/*.wav as one "source"
    and renders N_CROPS_PER_SOURCE(3) x N_AIRS(8) = 24 clips per source, each
    through an independently random feedback path.
  * Here, "solo" scenes mirror that exactly: every one of the same 49 tracks is
    forced onto the mic (n_mic=1, mic_stems=[that track]) and rendered through
    24 independently-random rooms/scenarios (3 "variation" x 8 "room" draws,
    same multiplier as HSI's crops x airs) -- the only difference from HSI is
    that the other tracks in the beat still play cleanly into the mix, since
    this is the multichannel case.
  * "pair" scenes cover the n_mic=2 case (your "or 2 of the files loop with
    themselves"): per beat, 24 more renders (same 3x8 grid) with n_mic=2 and
    the pair chosen at random each time, same as the original generator did.

Does NOT re-decode the original stems_raw audio (not needed, and may not even
be present locally -- see generate_stems_dataset.py's docstring) and does NOT
touch any clip already on disk: Sources/, sources.csv, and the existing
Music/Rejected/RIRs entries (beat*_s1..s3) are untouched. New clips use the
"_solo_" / "_pair_" naming below so they can never collide with the old
"_sN" names. qc_report.csv is appended to, not rewritten.

Usage:
    ../.venv/bin/python generate_stems_dataset_more.py \
        --out ../Howling_Corrupted_Stems_HCS --jobs 8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_stems_dataset as gsd  # noqa: E402
import room_feedback as rf  # noqa: E402

N_VARIATIONS = 3   # matches generate_single_instrument_dataset.N_CROPS_PER_SOURCE
N_ROOMS = 8        # matches generate_single_instrument_dataset.N_AIRS
SEED = 239         # different from the original generator's 238 so RNG streams never collide

# globals set per-beat by _init_worker, read inside the worker processes
_G: dict = {}


def load_track(path, fs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, x = wavfile.read(path)
    assert sr == fs, f"{path} is {sr} Hz, expected {fs}"
    return x.astype(float)


def _init_worker(stems, active, out_names, beat, bs, out_dir, fs):
    _G.update(stems=stems, active=active, out_names=out_names, beat=beat, bs=bs,
             out_dir=Path(out_dir), fs=fs)


def _render_one(cname, seed_tuple, n_mic, mic_stems):
    stems, active = _G["stems"], _G["active"]
    out_names, beat, bs, out, fs = _G["out_names"], _G["beat"], _G["bs"], _G["out_dir"], _G["fs"]
    rng = np.random.default_rng(list(seed_tuple))
    clip = rf.render_clip(stems, rng, fs=fs, n_mic=n_mic, mic_stems=mic_stems, active=active)
    first = clip.mic_stems[0]
    rise, peak_hz, peak_ok = gsd.qc(clip.outputs[first], clip.msg.freq_hz, clip.onset_s, fs)
    status = "ok" if rise >= gsd.MIN_RISE_DB and peak_ok else \
             ("no_howl" if rise < gsd.MIN_RISE_DB else "wrong_peak")
    folder = out / ("Music" if status == "ok" else "Rejected") / cname
    folder.mkdir(parents=True, exist_ok=True)
    for k, out_name in enumerate(out_names):
        gsd.write_f32(folder / out_name, clip.outputs[k], fs)
    gsd.write_f32(folder / "pa_out.wav", clip.pa.T, fs)

    sc = clip.scene
    speakers = "|".join(f"{kind}@{gsd.xyz(s.pos)}" for kind, s in zip(sc.speaker_kinds, sc.speakers))
    with open(folder / f"{cname}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(gsd.CLIP_HEADER)
        for k, out_name in enumerate(out_names):
            is_mic = k in clip.mic_stems
            m = clip.mic_stems.index(k) if is_mic else None
            w.writerow([
                out_name, f"{beat}/{out_name}", "yes" if active[k] else "no",
                "mic" if is_mic else "line",
                "yes" if is_mic else "no", "" if m is None else m + 1,
                "" if m is None else f"{20 * np.log10(clip.g_rel[m]):.2f}",
                f"{clip.msg.freq_hz:e}" if is_mic else "",
                f"{clip.onset_s:.2f}" if is_mic else "",
                clip.scenario, f"{clip.margin_db:.2f}",
                f"{clip.gain_db[0]:.2f}", f"{clip.gain_db[-1]:.2f}",
                f"{1000 * clip.delay / fs:.2f}", gsd.xyz(sc.dims), f"{sc.rt60:.2f}",
                f"{sc.band_hz[0]:.0f}-{sc.band_hz[1]:.0f}", speakers,
                "" if m is None else gsd.xyz(sc.mics[m].pos),
                "" if m is None else gsd.xyz(clip.walk_end[m]),
                fs, gsd.CLIP_S, clip.notes])
    np.savez_compressed(
        out / "RIRs" / f"{cname}.npz",
        F=clip.F.astype(np.float32), H=clip.H.astype(np.float32),
        knots_s=clip.knots_s, R=clip.R, A=clip.A, g_rel=clip.g_rel,
        gain_db=clip.gain_db.astype(np.float32), delay=clip.delay, fs=fs,
        mic_stems=np.array(clip.mic_stems), msg_db=clip.msg.msg_db,
        msg_freq_hz=clip.msg.freq_hz, onset_s=clip.onset_s)
    pa_clip = float(np.mean(np.abs(clip.pa[:, -5 * fs:]) >= 1))
    return {
        "clip": cname, "beat": beat, "scenario": clip.scenario, "n_mic": len(clip.mic_stems),
        "msg_freq_hz": f"{clip.msg.freq_hz:.1f}", "onset_s": f"{clip.onset_s:.2f}",
        "howl_rise_db": f"{rise:.1f}", "max_rise_hz": f"{peak_hz:.1f}",
        "pa_clip_frac": f"{pa_clip:.3f}", "status": status, "notes": clip.notes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="existing Howling_Corrupted_Stems_HCS dir")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--fs", type=int, default=16000)
    args = ap.parse_args()
    out = Path(args.out)
    fs = args.fs

    qc_path = out / "qc_report.csv"
    sources_path = out / "sources.csv"
    qc_is_new = not qc_path.exists()
    fieldnames = ["clip", "beat", "scenario", "n_mic", "msg_freq_hz", "onset_s",
                 "howl_rise_db", "max_rise_hz", "pa_clip_frac", "status", "notes"]
    qc_f = open(qc_path, "a", newline="")
    qc_w = csv.DictWriter(qc_f, fieldnames=fieldnames)
    if qc_is_new:
        qc_w.writeheader()

    beats_tracks: dict[str, list[tuple[str, bool]]] = {}
    with open(sources_path, newline="") as f:
        for row in csv.DictReader(f):
            beats_tracks.setdefault(row["beat"], []).append(
                (row["stem_file"], row["playing_in_window"] == "yes"))

    source_idx = 0  # global counter across all tracks in all beats, like HSI's per-source seed
    n_ok = n_total = 0
    for beat, pairs in beats_tracks.items():
        bs = gsd.slug(beat)
        src_dir = out / "Sources" / bs
        out_names = [p[0] for p in pairs]
        active = np.array([p[1] for p in pairs])
        stems = np.stack([load_track(src_dir / nm, fs) for nm in out_names])
        active_idx = np.nonzero(active)[0]

        tasks = []
        for local_idx in active_idx:
            for v in range(N_VARIATIONS):
                for r in range(N_ROOMS):
                    cname = f"{bs}_solo_t{local_idx}_{v}{r}"
                    tasks.append((cname, (SEED, source_idx, v, r), 1, [int(local_idx)]))
            source_idx += 1
        if len(active_idx) >= 2:
            for v in range(N_VARIATIONS):
                for r in range(N_ROOMS):
                    cname = f"{bs}_pair_{v}{r}"
                    tasks.append((cname, (SEED, 100_000 + source_idx, v, r), 2, None))

        print(f"{beat}: {len(out_names)} tracks ({len(active_idx)} active) -> "
              f"{len(tasks)} new renders", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker,
                                 initargs=(stems, active, out_names, beat, bs, str(out), fs)) as ex:
            futures = [ex.submit(_render_one, *t) for t in tasks]
            for i, fut in enumerate(futures, 1):
                row = fut.result()
                qc_w.writerow(row)
                qc_f.flush()
                n_total += 1
                n_ok += row["status"] == "ok"
                print(f"  {i}/{len(tasks)} {row['clip']:28s} {row['status']:10s} "
                      f"{row['scenario']:5s} n_mic={row['n_mic']} "
                      f"rise={row['howl_rise_db']} dB", flush=True)

    qc_f.close()
    print(f"\ndone: {n_ok}/{n_total} ok, saved to {qc_path}")


if __name__ == "__main__":
    main()

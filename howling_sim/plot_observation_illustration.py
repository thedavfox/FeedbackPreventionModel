"""Illustrates ONE real observation from the best-accuracy single-loop model
(175ms frame / 25ms gap / 200ms hop) against the comparison frame IPMP (peak
persistence) is actually computed from, using real audio and real feature
values -- not a schematic.

What this draws, precisely matching hsi_features_window.FeatureExtractor.step:
  * TOP panel: the CURRENT decision's frame, y[e-FRAME_N:e] -- the audio the
    policy is looking at RIGHT NOW. x=0 is this frame's own start; it spans
    [0, FRAME_MS].
  * BOTTOM panel: one frame from the extractor's history buffer (self.cands/
    self.db, a deque of up to HIST_FRAMES=16 past frames) -- specifically the
    immediately preceding decision's frame (lag=1). It spans [-HOP_MS,
    -HOP_MS+FRAME_MS] = [-200,-25] for this config, i.e. it ends exactly
    GAP_MS=25ms before the current frame starts -- the gap between them
    (shaded) is audio NEITHER frame examines, a direct consequence of
    hop_ms > frame_ms.
  * IPMP (the "similarity score") asks, for the current frame's chosen peak
    bin k: across every saved past frame, was there a candidate peak within
    +/-1 FFT bin of k? The fraction that say yes IS ipmp. This figure draws
    ONE of those up to 16 pairwise comparisons (vs the immediately preceding
    frame) -- the dashed connector lines link the dominant-tone's last
    crests in the comparison frame to its first crests in the current frame,
    i.e. "the same oscillation, still here one frame later" -- and reports
    the real ipmp value (from all 16 comparisons) alongside it.
  * The colored overlay is NOT a separate signal -- it's the single FFT bin
    (k) the extractor locked onto, reconstructed as a pure tone from that
    bin's own complex coefficient. It's only drawn over a short ~18ms
    window right at the boundary nearest the gap, not across the whole
    175ms frame: at 617 Hz a frame holds ~108 cycles, far more than a
    normal-width chart can resolve, so stretching the overlay across the
    whole frame just renders as a solid, uninformative block (tried first,
    looked wrong, fixed here). A short zoomed slice is where individual
    cycles are actually visible, which is also exactly where the matched
    crests being connected live.

Usage:
    ../.venv/bin/python plot_observation_illustration.py \
        --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --clip single_00100101 \
        --out-dir ../results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import hsi_ground_truth as gt  # noqa: E402
import hsi_ground_truth_window as gtw  # noqa: E402
from hsi_features_window import FeatureWindow, load_mono, FEATURE_NAMES  # noqa: E402

FS = 16000


def bin_amp_phase(frame: np.ndarray, k: int, fs: int = FS) -> tuple[float, float, float]:
    """Amplitude, phase, and Hz of bin k's own complex FFT coefficient --
    what the extractor's chosen peak looks like, isolated from the rest of
    the signal."""
    n = len(frame)
    coeff = np.fft.rfft(frame)[k]
    return 2 * np.abs(coeff) / n, np.angle(coeff), k * fs / n


def eval_tone(amp: float, phase: float, freq_hz: float, t_ms: np.ndarray) -> np.ndarray:
    """The reconstructed tone at arbitrary (fine-grained) time points, in ms."""
    return amp * np.cos(2 * np.pi * freq_hz * (t_ms / 1000) + phase)


def crests(tone: np.ndarray, t_ms: np.ndarray, min_sep_ms: float) -> np.ndarray:
    """Local-maxima indices of a (quasi-)periodic tone, at least min_sep_ms
    apart (avoids flagging FFT/quantisation jitter as separate crests)."""
    is_peak = (tone[1:-1] > tone[:-2]) & (tone[1:-1] >= tone[2:])
    idx = np.nonzero(is_peak)[0] + 1
    keep = []
    last_t = -np.inf
    for i in idx:
        if t_ms[i] - last_t >= min_sep_ms:
            keep.append(i)
            last_t = t_ms[i]
    return np.array(keep, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi-root", type=Path, required=True)
    ap.add_argument("--clip", default="single_00100101")
    ap.add_argument("--out-dir", type=Path, default=Path("../results"))
    args = ap.parse_args()

    cfg = FeatureWindow(175, 200)   # the best-accuracy single-loop config
    rows = gt.load_qc_report(args.hsi_root)
    row = next(r for r in rows if r["clip"] == args.clip)
    y = load_mono(args.hsi_root / "Music" / f"{row['clip']}.wav")
    ends = cfg.decision_ends(len(y))
    states = gtw.decision_states(row, cfg)

    ex = cfg.extractor()
    step_obs = []
    for e in ends:
        step_obs.append((ex.step(y, e), ex.peak_hz))
    # pick the step used in the figure: first "building"-state step with
    # strong persistence, a real, representative pre-howl observation
    i_cur = next(i for i in range(len(ends)) if states[i] == 1 and step_obs[i][0][3] >= 0.8)
    i_cmp = i_cur - 1
    obs_cur, peak_hz = step_obs[i_cur]
    papr, phpr, pnpr, ipmp, imsd, slope = obs_cur

    e_cur, e_cmp = ends[i_cur], ends[i_cmp]
    frame_cur = y[e_cur - cfg.FRAME_N:e_cur]
    frame_cmp = y[e_cmp - cfg.FRAME_N:e_cmp]
    k = int(round(peak_hz * cfg.FRAME_N / FS))

    t_cur = np.arange(cfg.FRAME_N) / FS * 1000               # [0, FRAME_MS]
    offset_ms = -(e_cur - e_cmp) / FS * 1000                 # -HOP_MS
    t_cmp = t_cur + offset_ms                                 # [-HOP_MS, -HOP_MS+FRAME_MS]

    amp_cur, phase_cur, freq_hz = bin_amp_phase(frame_cur, k)
    amp_cmp, phase_cmp, _ = bin_amp_phase(frame_cmp, k)

    # Only reconstruct+draw the tone over a short window right at the edge
    # nearest the gap -- enough milliseconds to show real, visible cycles
    # (see module docstring for why NOT the whole 175ms frame), evaluated at
    # fine resolution since it's an analytic reconstruction, not bound to
    # the audio's own sample grid.
    zoom_ms = 18.0
    t_zoom_cur = np.linspace(0, zoom_ms, 600)
    t_zoom_cmp = np.linspace(t_cmp[-1] - zoom_ms, t_cmp[-1], 600)
    tone_zoom_cur = eval_tone(amp_cur, phase_cur, freq_hz, t_zoom_cur)
    tone_zoom_cmp = eval_tone(amp_cmp, phase_cmp, freq_hz, t_zoom_cmp)

    # The comparison frame is earlier in the build-up, so its 617Hz bin is
    # genuinely much quieter than the current frame's -- real, not a bug.
    # Both get the SAME multiplicative boost (computed from the quieter one)
    # so the figure stays legible without misrepresenting their true relative
    # growth in amplitude between the two frames.
    amp_factor = 0.4 * np.abs(frame_cmp).max() / amp_cmp
    tone_zoom_cur_vis = tone_zoom_cur * amp_factor
    tone_zoom_cmp_vis = tone_zoom_cmp * amp_factor

    min_sep = 1000 / freq_hz * 0.9
    n_mark = 2
    cr_cur = crests(tone_zoom_cur_vis, t_zoom_cur, min_sep)[:n_mark]
    cr_cmp = crests(tone_zoom_cmp_vis, t_zoom_cmp, min_sep)[-n_mark:]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)

    ax_top.plot(t_cur, frame_cur, color="0.75", linewidth=0.8, label="raw audio")
    ax_top.plot(t_zoom_cur, tone_zoom_cur_vis, color="tab:blue", linewidth=1.8,
               label=f"isolated {peak_hz:.0f} Hz bin, zoomed (x{amp_factor:.0f})")
    ax_top.plot(t_zoom_cur[cr_cur], tone_zoom_cur_vis[cr_cur], "o", color="tab:blue",
               markersize=7, zorder=5)
    ax_top.set_ylabel("Amplitude\n(current frame)")
    ax_top.set_title(f"CURRENT observation -- decision at t={ends[i_cur]/FS:.2f}s in "
                     f"{row['clip']} (state: building)", fontsize=11)
    ax_top.legend(loc="center left", frameon=False, fontsize=9)
    ax_top.axhline(0, color="black", linewidth=0.5)

    ax_bot.plot(t_cmp, frame_cmp, color="0.75", linewidth=0.8, label="raw audio")
    ax_bot.plot(t_zoom_cmp, tone_zoom_cmp_vis, color="tab:orange", linewidth=1.8,
               label=f"same {peak_hz:.0f} Hz bin, zoomed, one frame earlier (x{amp_factor:.0f})")
    ax_bot.plot(t_zoom_cmp[cr_cmp], tone_zoom_cmp_vis[cr_cmp], "o", color="tab:orange",
               markersize=7, zorder=5)
    ax_bot.set_ylabel("Amplitude\n(comparison frame)")
    ax_bot.set_title(f"COMPARISON frame -- one decision (hop) earlier, "
                     f"t={ends[i_cmp]/FS:.2f}s", fontsize=11)
    ax_bot.legend(loc="upper right", frameon=False, fontsize=9)
    ax_bot.axhline(0, color="black", linewidth=0.5)
    ax_bot.set_xlabel("Time (ms), 0 = current frame's start")

    gap_lo, gap_hi = t_cmp[-1], t_cur[0]
    for ax in (ax_top, ax_bot):
        ax.axvspan(gap_lo, gap_hi, color="0.9", zorder=0)
    ax_top.annotate(f"{gap_hi - gap_lo:.0f} ms gap\n(hop > frame:\nnever examined)",
                    ((gap_lo + gap_hi) / 2, ax_top.get_ylim()[1] * 0.97), ha="center",
                    va="top", fontsize=8, color="0.4")

    n_link = min(2, len(cr_cur), len(cr_cmp))
    for j in range(n_link):
        i_from = cr_cmp[-(n_link - j)]
        i_to = cr_cur[j]
        con = ConnectionPatch(xyA=(t_zoom_cmp[i_from], tone_zoom_cmp_vis[i_from]),
                             coordsA=ax_bot.transData,
                             xyB=(t_zoom_cur[i_to], tone_zoom_cur_vis[i_to]),
                             coordsB=ax_top.transData,
                             color="tab:green", linestyle="--", linewidth=1.3, zorder=10)
        fig.add_artist(con)

    info = (f"Peak locked at {peak_hz:.0f} Hz (FFT bin {k})\n\n"
           f"PAPR (peak/average power)\n  = {papr:.1f} dB\n\n"
           f"PHPR (peak/harmonic power)\n  = {phpr:.1f} dB\n\n"
           f"PNPR (peak/neighbour power)\n  = {pnpr:.1f} dB\n\n"
           f"IPMP (peak persistence,\nthis comparison's score)\n  = {ipmp:.3f}\n"
           f"  = {int(round(ipmp * 16))} of the last 16 frames\n"
           f"    had a candidate peak\n    within +/-1 bin of this one")
    fig.text(0.76, 0.5, info, fontsize=9.5, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.6"), va="center",
            ha="left")

    fig.suptitle("What one single-loop observation actually is: a frame, and what it's "
                 "compared against", fontsize=13)
    fig.tight_layout(rect=[0, 0, 0.74, 0.96])
    out = args.out_dir / "fig_observation_illustration.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    print(f"clip={row['clip']} i_cur={i_cur} i_cmp={i_cmp} peak_hz={peak_hz:.1f} "
         f"ipmp={ipmp:.3f} n_crests_cur={len(cr_cur)} n_crests_cmp={len(cr_cmp)}")


if __name__ == "__main__":
    main()

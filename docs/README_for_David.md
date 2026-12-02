# For David: what changed in the single-instrument pipeline

Owen, 30 Nov 2026.
Update, 2 Dec 2026: `audio-only-pomdp` is merged to `main`; the fixes in section 6 are on `pomdp-fixes-and-learnings`. Section 5's result is corrected there.

## Short version

1. We found a leak in HSI and fixed it; the dataset was regenerated.
2. Your policy now runs on one 16 ms clock everywhere, with baselines next to it.
3. We dropped the known-gain observation and made the policy audio-only, with five standard howling-detection features plus your growth slope.
4. Audio-only does not yet beat a simple threshold rule; `docs/plan_audio_only.md` says why and what we are trying next (notch filters, audible states).

## 1. The MSG leak (dataset regenerated)

Randomising MSG per clip was the right idea, but every clip still started exactly 6 dB below its MSG (start gain = MSG - 6).
So the first known-gain reading gave MSG away exactly.
Now the starting gap below MSG is drawn independently, uniform 4 to 10 dB (`START_BELOW_MSG_DB_RANGE` and `sample_levels` in `generate_single_instrument_dataset.py`).
The lower bound is above 3 dB so every clip still starts "stable".
HSI was regenerated with the same seed: 744 ok, 410 wrong_peak, 22 no_howl (was 728 / 427 / 21).
Gains in the CSVs now have two decimals instead of one.

With the leak fixed, a fixed gain cap still beat every POMDP variant: every simulated room's MSG is at least 6 dB, so capping the gain at 5.75 dB never howls.
That is why we moved to audio only: a real fader reading has an unknown, venue-dependent offset from the loop's MSG, so gain cannot carry that information in practice.

## 2. One decision clock

Before, the transition matrix used 10 ms steps, the observation model 16 ms frames, and the live controller decided once per mixer delay (20 to 30 ms).
Now `hsi_features.HOP_MS` (16 ms) is the step for all three.
- `howling_sim.simulate_loop` takes `block=`; blocks shorter than the delay stay exact (tested against the naive loop), so the controller can act every 16 ms.
- `hsi_features.decision_ends(n)` gives the decision samples; `hsi_ground_truth.decision_states(row)` labels them.
- One `FeatureExtractor` is used offline and live; a test checks the live and offline features are identical.
- Model files store `hop_ms`, and evaluation refuses a model built on another clock.

## 3. Audio-only POMDP

| Part | Before | Now |
|---|---|---|
| Observation | howl_score, loop_score, growth, known gain | PAPR, PHPR, PNPR, IPMP, IMSD, slope (`hsi_features.py`) |
| Observation model | diagonal Gaussian per state | per-feature histograms on quantile bins, tempered by tau (`hsi_pomdp.NaiveBayesObs`) |
| Reward | -100 per howling step, -4 per cut once | -100 per second howling, -1 per dB per second a cut stays in place |
| Discount | 0.95 per step (about 0.3 s ahead) | 1 - 16 ms / 5 s (about 5 s ahead) |
| Repeat cuts | hysteresis (set to 0) | 0.5 s refractory gate |
| Evaluation | QMDP only | QMDP vs threshold rule vs never cut, tau and rule thresholds tuned on training clips |

Why the reward changed: with a one-off 4-point cut cost against 100 per 16 ms howling step, cutting at t = 0 was optimal.

Why `loop_score` went: it searched for the 20 to 30 ms loop delay inside a 32 ms frame, where only a few samples overlap at those lags.

The five features follow van Waterschoot and Moonen, "Fifty years of acoustic feedback control", Proc. IEEE 99(2), 2011.
They are written from the paper's definitions (no code copied) and each has a test on a synthetic signal.

The policies share one interface (`reset()`, `decide(t, obs)`); `hsi_live.run_policy` runs any of them in the closed loop.

## Results now

Held-out test, 145 clips, 10 tracks:

| Policy | Howl rate | False cuts per clip | Gain lost (dB) | Reward |
|---|---|---|---|---|
| POMDP | 0.68 | 3.3 | 17.8 | -210 |
| Threshold rule | 0.28 | 5.9 | 25.6 | -189 |
| Never cut | 1.00 | 0 | 0 | -570 |

`results/fig4_features_by_state.png` is the key figure: audio separates "howling" from the rest, but not the pre-howl states from each other.
The plan document covers what we are changing.

## 5. Notch filters and audible states (experiment)

Following the plan, we tested changes 2 to 4 (`docs/plan_audio_only.md`, "Experiment results").
- `hsi_notch.py`: notch bank simulated inside the loop (`simulate_loop(filt=...)`, exact; tested against a sample-by-sample loop).
- `hsi_audible.py`: audible states (none, emerging, loud) from the howl rise over the clean source, with hysteresis; semi-MDP model where a notch is a 0.5 s macro-action; audible POMDP policy.
- `run_audible_experiment.py`: exploration, model fitting (keep dynamics from no-intervention runs), tuning on training clips, test, figures 5 to 7.
- `calibrate_audible.py`: how the state thresholds were chosen.

Result: the audible POMDP scored -159 against -185 for the notch rule, and -126 for a broadband-cut rule.
**That POMDP result was misleading; see section 6.**

## 6. Fixes to the audible POMDP and full-song tests

- The first fit's Q was wrong: it notched in silence and waited in "emerging", because exploration notches were chosen by a rule and "keep" and "notch" were modelled over different durations.
- `hsi_audible.paired_macro_counts` / `paired_macro_q`: one notch against the same clip with none, over the same 0.5 s. Test reward is now -151 (notch rule -185, cut rule -126).
- `AudibleQMDPPolicy(act_bias=...)`: sensitivity. It adds false notches more than earlier ones.
- `hsi_live.run_loop`: the live loop on any audio; `simulate_closed_loop` uses it.
- `run_full_songs.py`: complete songs in new rooms, with `--profile push` or `startstop` (feedback starts and stops). Song audio is not in the repo.
- `docs/learnings.md`: what we learned, as guidelines. Please read the first section.

## Rerun everything

```
cd howling_sim
../.venv/bin/python -m pytest -q
../.venv/bin/python generate_single_instrument_dataset.py --out ../Howling_Corrupted_SingleInstrument_HSI
../.venv/bin/python build_transition_matrix_single.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --out transition_matrix_single.npz
../.venv/bin/python build_observation_model_single.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --out observation_model_single.npz
../.venv/bin/python visualize_single_instrument.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --transition transition_matrix_single.npz --observation observation_model_single.npz --out-dir ../results
```

Clear `Music/` and `Rejected/` in the HSI folder before regenerating, or clips whose QC status changed leave stale copies behind.
Evaluation runs clips in parallel (`--jobs`, default all cores) and takes about 3 minutes on 10 cores.

Notch / audible experiment (about 8 minutes on 10 cores; needs `observation_model_single.npz` for the rule thresholds):

```
../.venv/bin/python run_audible_experiment.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI --rules observation_model_single.npz --out-dir ../results
```

Paired fit and sensitivity sweep (about 12 minutes on 10 cores), then songs (about a minute):

```
../.venv/bin/python run_sensitivity_experiment.py --hsi-root ../Howling_Corrupted_SingleInstrument_HSI
../.venv/bin/python run_full_songs.py --songs <folder with */mp3/*.mp3> --profile startstop --out ../listening_start_stop
```

## Still open from your code

- `HSI/Sources/instr_SSS.wav` only matches the first of the three crops per track (evaluation re-cuts from the original file, so results are unaffected).
- About 35% of clips are rejected as wrong_peak: an overshoot up to 3 dB lets a second mode win, and QC takes the loudest bin at the end as the howl (HCS uses the bin that rose most).
- Rooms are shared between train and test; we agreed to leave the split as is for now.
- `build_transition_matrix.py` line 64 has an unused variable, and its HCS walk clips interpolate MSG linearly between knots.

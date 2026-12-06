# Plan: audio-only feedback control

Owen and David, 30 Nov 2026.
Diagram of the current POMDP: https://claude.ai/artifact/LtbZvXK72U9kmLrdLpt92N (private to Owen; ask for access).

**Correction, 2 Dec 2026:** the experiment results below come from a first fit whose Q was wrong (it notched in silence and waited in "emerging").
The fixed model and its results are in "Corrected results"; lessons are in `docs/learnings.md`.

## Summary

The audio-only POMDP works end to end but does not yet beat a simple threshold rule.
The cause is the problem setup, not the solver: audio cannot see a howl before the loop goes unstable, every false alarm permanently cuts the whole channel, and the observation model never saw audio after a cut.
We will change the metric, the action, the hidden states and how the observation model is trained, in that order.
Changes 2 and 3 are being tested first (see "Experiment").

## Where we are

Held-out test, 145 clips from 10 tracks, mean across tracks.
The policy only hears the mic; it never sees the fader or the room's limit.

| Policy | Howl rate | False cuts per clip | Gain lost (dB) | Reward |
|---|---|---|---|---|
| POMDP, 6 audio features | 0.68 | 3.3 | 17.8 | -210 |
| Threshold rule, same features | 0.28 | 5.9 | 25.6 | -189 |
| Never cut | 1.00 | 0 | 0 | -570 |

"Howl rate" counts clips where the margin (room limit minus gain) went below 0 at any moment.
Figures: `results/fig1_clip_trajectory.png` to `results/fig4_features_by_state.png`.

## Why it underperforms

1. **Audio cannot see the pre-howl states.**
   In `fig4_features_by_state.png`, PHPR, PNPR and IMSD separate "howling" sharply from the rest, but "stable", "building" and "near threshold" look the same.
   The howl is not in the audio until the loop is already unstable, so a detector that waits for evidence always "howls" under the current metric.
   The rule's 3 s lead time comes from early false alarms, not prediction.
2. **A room close to its limit keeps ringing after a cut.**
   The observation model was trained on clips with no cuts, so it reads that ringing as howling and keeps cutting every 0.5 s (`fig1_clip_trajectory.png`).
3. **Cutting the whole channel is the wrong action for an audio-only device.**
   Each false alarm lowers everything by 4 dB for the rest of the song.
   Real feedback suppressors put a narrow notch at the detected frequency, so a false alarm costs almost nothing.

## Changes

### 1. Score what audio can achieve

- Replace "did the margin ever go below 0" with how much howl the audience hears: seconds of audible howl, seconds of loud howl, and the peak howl level.
- Howl level is the rise of the mic signal above the clean source at the loudest bin (definition under change 3).
- Reward: 100 per second of loud howl, 20 per second of emerging howl, plus the cost of whatever the action removes, charged per second it stays in place.
- Keep the margin-based numbers in the report for comparison with earlier results.

### 2. Notch filter instead of a broadband cut

- Action NOTCH: put a narrow cut at the frequency of the peak the features were computed on.
- Filter: second-order peaking EQ (Audio EQ Cookbook form), -10 dB, bandwidth the larger of f/30 and 40 Hz.
- A repeat detection inside an existing notch deepens it by 10 dB, down to -30 dB; at most 8 notches, the oldest replaced first.
- Simulated inside the loop, between mixer gain and the loudspeaker.
  The filter only sees audio at least one loop delay old, so the block simulation stays exact; a test checks this against a sample-by-sample loop.
- Cost: 0.05 per dB of notch depth per second (a 10 dB notch costs about as much as a 0.5 dB broadband cut).
- No release yet: notches stay until the clip ends.
- Notching the howl frequency can let the next room mode howl later at a different frequency; the policy then has to notch again, which is what real suppressors do.

### 3. Hidden states defined by what you would hear

- Replace the four margin buckets with three audible states: **none**, **emerging**, **loud**.
- Ground truth from the simulator: per 64 ms frame on the 16 ms clock, the rise R of the mic signal over the clean source, at the bin where it is largest (60 to 7800 Hz).
  The clean-source reference per bin is its 95th-percentile level over the clip, floored 30 dB below its typical frame peak so silent bins cannot inflate R.
- Thresholds are calibrated on training clips before the ramp (no howl) and after onset (howl).
- Because the states are audible, the observation model can tell them apart, unlike the margin buckets.

### 4. Train on audio that includes interventions

- Run an exploration policy (a lenient threshold rule, plus occasional random notches) through the simulator on the training clips.
- Estimate everything from those runs: transitions under keep, transitions over the 0.5 s hold after a notch, the reward during the hold, and the observation model.
  This removes the guessed "cut makes the state one level safer" model and the no-cut observation mismatch.
- The notch becomes a 0.5 s macro-action (a semi-MDP): its value uses the state 0.5 s later, discounted by 0.5 s.
  During the hold the belief filter uses the transitions measured during holds.

## Experiment (changes 2 and 3, with 4 as the way to fit them)

Policies, all audio only, all with the same 0.5 s hold after an action:

| Policy | Action | Tuned on training clips |
|---|---|---|
| POMDP, audible states | notch | likelihood temperature |
| Threshold rule | notch | threshold quantile |
| Threshold rule | broadband 4 dB cut | threshold quantile |
| Never act | none | none |

Metrics on the held-out test clips: audible and loud howl seconds, peak howl level, actions per clip, false actions (taken in state "none"), loudness removed, reward, and the old margin-based howl rate.

The test succeeds if:
- the notch actions cut loud-howl seconds at least as much as the broadband cut while removing far less loudness;
- the POMDP beats the notch rule on reward.

## Experiment results (30 Nov 2026)

Held-out test, 145 clips from 10 tracks, mean across tracks.
Code: `howling_sim/run_audible_experiment.py`; tables `results/audible_*.csv`; figures `results/fig5` to `fig7`.

| Policy | Loud howl (s) | Audible howl (s) | False actions | Music lost (dB) | Reward |
|---|---|---|---|---|---|
| POMDP, audible states, notch | 0.75 | 2.70 | 8.0 | 4.9 | -159 |
| Threshold rule, notch | 0.94 | 2.89 | 7.0 | 6.3 | -185 |
| Threshold rule, 4 dB cut | 0.52 | 1.60 | 1.7 | 9.8 | -126 |
| Never act | 3.49 | 4.74 | 0 | 0 | -374 |

What we learned:
- **The audible-state POMDP scored better than its matched notch rule, but not for the right reason.** Its Q preferred to notch in "none" and to wait in "emerging", so much of the score came from frequent notching; see "Corrected results".
- **The broadband-cut rule still has the best reward**, and removes more music by the end of the clip (9.8 vs 4.9 dB), but per second, which is what the reward charges, the gap is small (-53 vs -45).
  The ranking depends on how much we charge per dB of music lost (1 per dB per second here); that weight is a judgment call we should agree on.
- **A single notch often does not end a howl:** 0.5 s after a notch made in the "loud" state, the howl is still loud 63% of the time.
  This comes from confounded exploration runs; the paired estimate is 29% (98% with no notch).
  Two causes: after the howl frequency is notched, the next room mode can howl at a new frequency (the gain is still past the original limit), and false notches land on the instrument's own partials (about 0.47 dB of music each).

Four runs were needed; each fix is now in the code and has a test:
1. The first model learned "keep" transitions from exploration runs where earlier notches were still in the loop, so it thought loud howls end by themselves and never acted. Keep dynamics now come from no-intervention runs.
2. Notches were charged by depth (0.05 per dB per second), which badly understates what a notch removes from a single instrument. All actions are now charged by the music loudness they actually remove.
3. The howl rise jitters around the thresholds, so the state labels flickered. States now use hysteresis (enter emerging at 15 dB, leave below 8; enter loud at 30, leave below 22), calibrated on training clips.
4. With 8 notch slots and about 10 notches per clip, false notches evicted the real one. The bank now drops the shallowest notch first.
Tables from runs 1 to 3 are kept as `results/audible_*_run1..3.csv`.

## Corrected results (2 Dec 2026)

The notch and keep models are now fitted from paired runs: one notch at a random time against the same clip with none, both scored over the next 0.5 s (`run_sensitivity_experiment.py`, `audible_model_paired.npz`).
Q(notch) - Q(keep) is now -3.6 (none), +7.3 (emerging), +35.2 (loud).
Temperature 0.1 and bias -1 were chosen on training clips.

| Policy | Loud howl (s) | Audible howl (s) | False actions | Reward |
|---|---|---|---|---|
| POMDP, paired fit | 0.77 | 2.77 | 4.5 | -151 |
| POMDP, first fit | 0.75 | 2.70 | 8.0 | -159 |
| Threshold rule, notch | 0.94 | 2.89 | 7.0 | -185 |
| Threshold rule, 4 dB cut | 0.52 | 1.60 | 1.7 | -126 |

`act_bias` sweeps the POMDP's sensitivity; more sensitivity adds false notches rather than earlier ones (`results/sensitivity_test.csv`).
Six complete songs, pushed over the limit and start/stop: `run_full_songs.py`, `results/full_songs_push.csv`, `results/full_songs_startstop.csv`.
Figures 5 to 7 show the first fit.

Next steps, in order:
1. **Notch and cut release**, so false actions and stopped feedback recover. Start/stop songs show why.
2. **Agree the music-loss weight** and report the trade-off curve, not one point.
3. **Action set keep / notch / cut:** notch first, cut when a howl survives a notch; the semi-MDP handles this directly.
4. **Fewer false notches:** longer frames or interpolated peak frequency, and a feature that separates a howl from a sustained note (for example, whether the peak's frequency drifts).

## Risks and open questions

- **Labels depend on two thresholds** (emerging, loud); results will be reported for the calibrated values, with a check that small changes do not flip conclusions.
- **Peak frequency accuracy:** 15.6 Hz bins can miss a low howl by up to 8 Hz; the 40 Hz minimum bandwidth covers this.
- **Several howl frequencies at once:** the policy notches one per action; the 8-notch bank allows several.
- **Notch release** (slowly restoring notches when the howl is gone) is left for later.
- **Train/test split:** unchanged for now (by track; rooms shared), as agreed; revisit once the method works.
- **Multi-mic stems (HCS)** are out of scope until the single-instrument case works.

# Plan: audio-only feedback control

Owen and David, 30 Nov 2026.
Diagram of the current POMDP: https://claude.ai/artifact/LtbZvXK72U9kmLrdLpt92N (private to Owen; ask for access).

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

## Risks and open questions

- **Labels depend on two thresholds** (emerging, loud); results will be reported for the calibrated values, with a check that small changes do not flip conclusions.
- **Peak frequency accuracy:** 15.6 Hz bins can miss a low howl by up to 8 Hz; the 40 Hz minimum bandwidth covers this.
- **Several howl frequencies at once:** the policy notches one per action; the 8-notch bank allows several.
- **Notch release** (slowly restoring notches when the howl is gone) is left for later.
- **Train/test split:** unchanged for now (by track; rooms shared), as agreed; revisit once the method works.
- **Multi-mic stems (HCS)** are out of scope until the single-instrument case works.

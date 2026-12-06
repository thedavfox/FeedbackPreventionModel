# Learnings and guidelines

What we learned building the audio-only feedback POMDP, written so neither we nor an agent repeats the mistakes.
The evidence behind each point is in `results/` and `docs/plan_audio_only.md`.

## Where things stand

Held-out test, 145 clips from 10 tracks, mean across tracks:

| Policy | Loud howl (s) | Audible howl (s) | False actions | Howl penalty | Music penalty | Reward |
|---|---|---|---|---|---|---|
| Cut rule (4 dB) | 0.52 | 1.60 | 1.7 | -74 | -53 | **-126** |
| **POMDP, notch (paired fit)** | 0.77 | 2.77 | 4.5 | -117 | -34 | **-151** |
| POMDP, notch (first fit) | 0.75 | 2.70 | 8.0 | -114 | -45 | -159 |
| Notch rule | 0.94 | 2.89 | 7.0 | -133 | -52 | -185 |
| Never act | 3.49 | 4.74 | 0 | -374 | 0 | -374 |

Six complete songs that no model was trained on, in new rooms, mean reward per minute:

| Policy | Pushed over the limit and left there | Feedback starts and stops |
|---|---|---|
| **POMDP, notch (paired fit)** | **-417** | **-402** |
| Cut rule | -717 | -826 |
| Notch rule | -1069 | -1129 |
| Never act | -4974 | -1944 |

- Paired reward difference of the POMDP, 95% interval over the 10 test tracks: +33.5 [+21.0, +47.5] over the notch rule, +8.0 [-2.4, +18.5] over the first fit, -24.6 [-60.9, +6.2] against the cut rule. Only the first is clear of zero.
- The POMDP beats the notch rule on 111 of 145 test clips and on all six songs, under both fader profiles.
- The cut rule still beats it on test clips, and on 2 of 6 (pushed) and 3 of 6 (start/stop) songs; its song average is dragged down by songs where it cuts far too much (up to 60 dB).
- On songs the POMDP leaves 33 to 45 s of audible ringing, against about 15 s for the cut rule.

## Learning the model

1. **Look at Q by state before trusting a score.**
   Our first audible POMDP scored better than the notch rule, and we reported it as working.
   Its Q preferred to notch in "none" and to wait in "emerging"; the score came largely from notching often.
   Guideline: print Q(notch) - Q(keep) per state for every fitted model and check its signs.
   An action at the first decision, when the belief is 100% "none", is a red flag.
2. **Compare actions from the same clip at the same moment.**
   A rule-driven explorer notches when things are going badly, so notches look harmful (confounding).
   Randomising notch times only moved Q in "emerging" from -11.2 to -9.9.
   Pairing one notch against the same clip with none, scored over the next 0.5 s, gave -3.6 (none), +7.3 (emerging), +35.2 (loud).
3. **Compare actions over the same duration.**
   "Keep" was a one-step transition and "notch" a 0.5 s jump.
   Multiplying one-step keep transitions out to 0.5 s said "emerging" returns to "none" 48% of the time; measured directly it is 20%.
   The labelled states are not Markov at 16 ms, so estimate long transitions directly.
4. **Notches work better than the exploration data suggested.**
   Paired: a loud howl is still loud 0.5 s later 29% of the time with a notch and 98% without.
   Exploration runs said 63% with a notch.
5. **Learn "keep" from runs with no intervention in the loop**, otherwise earlier notches make howls seem to end by themselves.
6. **State labels need hysteresis.**
   Thresholding a jittery signal makes states flicker, and the model then believes loud howls end on their own.

## Reward

7. **Report howl and music penalties separately.**
   "Half the music loss" (4.9 vs 9.8 dB) was true only at the end of the clip.
   What the reward charges is per second, where the gap was small (-45 vs -53).
8. **Charge what an action removes, not its size.**
   A cost based on notch depth badly understated what notches take from one instrument.
9. **The music weight decides the ranking.**
   At 1 per dB per second the cut rule wins on test clips.
   With behaviour fixed, the current POMDP ties it at a weight of about 2.3; policies would need retuning there.
   Agree the weight and show the trade-off curve.
10. **Open questions about the reward, best settled by listening.**
    Is emerging howl really 5 times milder than loud?
    Should music loss be capped (48 dB of cuts is already silence)?
    Should actions cost something, or tone damage from notches?

## Sensitivity and prediction

11. **More sensitivity is not prediction.**
    `act_bias` makes the policy notch on weaker evidence.
    The true howl frequency was notched before it was audible on 10% of test clips as tuned, 12% at bias +1, and 18% at a setting with 14 false actions per clip.
    Some of those hits are chance.
12. **Past a point sensitivity is spam.**
    Once the bias exceeds the cost of a notch in "none", the policy notches in every free slot and reward falls.
13. **Audio cannot see the pre-howl margin states** (`results/fig4_features_by_state.png`).
    Prediction needs a new clue; the best candidate is how long each frequency rings after a note, which should grow near the limit. Not tested.

## Actions

14. **Notches and cuts must be released.**
    Nothing is undone today, so in start/stop songs the cut rule leaves the music 14 dB quieter while feedback is off (POMDP 2.5 dB).
    This is the next thing to build.
15. **A notch at the wrong frequency is the main waste.**
    False notches land on instrument partials.
    The bank holds 8; drop the shallowest first so a confirmed notch survives.
16. **Notches struggle when the gain is far over the limit**, because several frequencies can howl in turn. A keep / notch / cut action set would let a cut take over.

## Experiments and evaluation

17. **Check the data for leaks first.**
    Every clip started 6 dB under its limit, so the first gain reading gave the limit away.
    After the fix, a fixed gain cap still won because every simulated limit is at least 6 dB; a real device cannot know that offset, hence audio only.
18. **One decision clock for everything:** transitions, observations, labels and live control all step at 16 ms.
19. **Never show the policy what it would not have live** (fader gain, room limit).
20. **Tune on training clips only, give every rule the same tuning effort, and report every policy on the same clips.**
    We have looked at the test set several times, so treat small gaps with caution, use paired differences, and hold out fresh rooms and tracks for the final result.
21. **Reproduce published numbers before comparing**, and keep the scoring fixed when changing what the policy sees.
22. **Test beyond the training clips.**
    Full songs and start/stop feedback exposed the missing release and the re-notching that 12 s clips hide.
    Six songs and one fader pattern is a small sample.
23. **Listen.**
    Listen to the mic signal for howl and the speaker feed for lost music; only the speaker feed carries cuts and notches.
    Rank by ear before reading the metrics.
24. **Write tests first and test simulation shortcuts against a sample-by-sample loop.**

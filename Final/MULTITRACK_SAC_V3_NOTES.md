# Persistent policy regularization experiment

## Evidence from V2

Source: `runs/multitrack_sac_v2_20261217_145807/progress.csv` and checkpoint JSONs.
Training minibatch mean squared action distance from the reference:

| Decision range | Mean reference MSE | Mean critic loss |
|---|---:|---:|
| 15k–100k | 0.00000207 | 0.833 |
| 100k–200k | 0.0000809 | 1.085 |
| 200k–500k | 0.3533 | 0.920 |
| 500k–approximately 1.98M | 0.2814 | 0.571 |

The regularizer linearly reached zero at 200k. Selection peaked at 75k (1.2510),
was 1.1842 at 200k and 0.4744 at 250k. Large policy drift coincided with poor
evaluation after the cutoff. Austria also regressed at 150k (score .548), then
recovered to 2.951 at 200k. Therefore zero regularization is not proven to be the
sole cause. Changing minibatch state distributions also affect the MSE comparison.
Critic loss did not steadily explode; TD loss alone cannot establish accurate
off-policy values or explain policy quality. Multi-track interference and loss of
previously useful replay states remain plausible contributors.

## Changes

- Resume actor, critics and optimizer states from checkpoint 75k, not latest V2.
- Reference becomes this selected shared actor. Keep a persistent penalty with
  weight 1000 on Circle/Austria and 25 on the three other training tracks.
- Half the penalty uses balanced current augmented replay; half uses retained raw
  early images (up to 128 per map, every fourth observation). These images survive
  ordinary ring-buffer eviction. Targets come from the frozen reference actor.
- Track identity is only a training label for weighting; the deployed policy
  still receives four grayscale images and emits two continuous controls.
- Retain the fixed-start setup, reward, critic optimizer rate, frozen actor encoder,
  five training tracks and validation protocol from V2. No held-out tuning.
- Reduce actor learning rate to 1e-6. An initial 100/10-weight pilot preserved
  Circle but failed both Austria episodes near .36; it was rejected.
- Promote a new best only when both Circle/Austria retain at least 90% of initial
  progress, in addition to improving total selection score. If either remains
  below 70% for two consecutive validations, restore the saved best actor,
  refresh its reference, clear actor optimizer state and halve actor learning
  rate (floor 1e-7). Critics remain trained. Every rollback gets its own log.
- No matching replay snapshot was saved at 75k, so refill a fresh buffer with
  5,000 critic-only decisions before resuming actor learning. The reference penalty
  does not decay or reset when the total step counter passes 200k.
- Fixed references can limit improvement on known maps. Weaker protection on new
  maps permits adaptation but cannot guarantee generalization or prevent all
  cross-track interference. This is regularized SAC, not standard unmodified SAC.

## Validation

`test_multitrack_sac_v3.py` runs 2,048 extra decisions, checks actor warmup and
subsequent updates, retained image serialization, finite weights, and checkpoint
prediction consistency. A short pilot cannot establish long-term superiority.
Use the same fixed-start/noise evaluation as V2 before starting the long run.
Original demo weights remain independent of this experimental run.
After the 24-hour budget, evaluate the selected best once on the two reserved
tracks and save `heldout.json`; it never affects selection or updates.

The stronger 2,048-step pilot retained both collision-free Circle laps
(1.5549/1.5525) and the standard-noise Austria episode (3.1592). The 3x-noise
Austria episode still collided at score .5469, so it did not pass a non-regression
claim. The long run is an exploratory continuation from the original 75k best,
not promotion of the pilot. Its actor refill is 5,000 rather than 512 decisions;
validation floors and tested rollback guard against continuing unobserved decay.
Two seeds per map are too few to claim robust performance or causal certainty.

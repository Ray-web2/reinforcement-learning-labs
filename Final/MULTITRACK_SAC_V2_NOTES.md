# Multi-track SAC revision

## Observed failure

The completed original run made 1,982,319 decisions. Its selected checkpoint (1,850,000)
avoided collisions but stopped early on four tracks. Reproduction at seed 7100 found:

| Track | Last new progress (s) | Remaining time without new progress (s) | Final 10 s mean motor |
|---|---:|---:|---:|
| Austria | 11.62 | 88.40 | -0.514 |
| Barcelona | 2.65 | 97.35 | -0.410 |
| Berlin | 10.49 | 89.51 | -0.623 |
| Torino | 6.65 | 93.35 | -0.130 |

The supplied MotorCompetition actuator sets target velocity to zero for negative
motor values: these are braking commands, not reverse acceleration.
Evidence: `runs/multitrack_diagnosis_20261217/summary.json` and per-track traces.

The old validation formula subtracted 0.5 per collision and emphasized the worst
track. This could prefer braking over useful progress followed by a collision.
Training used a small time penalty (0.02/s), a stall penalty of 1 after four seconds,
and immediate actor updates against randomly initialized Q heads. The formula
problem and stalled actions are confirmed. Q initialization, feature drift, and
replay imbalance are plausible contributors, not isolated causal findings.

## Revised experiment

- Same five train tracks, two reserved tracks, fixed grid starts, image-only inputs,
  and full continuous [-1,1] motor/steering actions. No random starting positions.
- Reward: newly reached high-water progress in approximate metres, minus 0.1/s,
  2 per collision, and 5 on a training stall. Two seconds below 0.1 m/s forward
  progress ends a training episode. Repeated backward/forward movement cannot earn
  the same positive progress reward twice.
- Validation: mean across maps of net progress + 0.25 lap-completion rate
  - 0.25 stall rate. Collision rate remains reported, but avoidance alone does not
  earn selection points. Evaluation still runs to collision or its original time
  limit, so brief stalls can recover. All maps stop on collision; this is not an
  exact reproduction of official Austria recovery scoring.
- Validation seeds 8100/8101 with 1x/3x noise; training uses 1x/2x/3x. These are
  chosen robustness settings, not a claim about undisclosed demo noise.
- Uniform track sampling from available replay entries, capacity 30,000. This
  balances sampled updates, not storage capacity or episode duration.
- Actor initialized from the previous run's starting policy, not its stalled best
  or final model. Fresh critic heads and replay use the corrected reward.
- First 15,000 decisions: actor learning rate zero while critics learn. Then actor
  learning rate 3e-6, critic rate 1e-4. Actor visual encoder stays frozen to protect
  pretrained features; actor control layers and critic encoders continue learning.
  This limits visual representation adaptation and is a tradeoff to evaluate.
- Gamma .995, tau .005, fixed entropy coefficient .001, initial log std -3,
  image shift pad 2. SAC remains DrQ-inspired, not an exact DrQ reproduction.
- Temporary action regularization against the initialized shared actor:
  `100 * max(0, 1 - decisions/200000) * MSE(current_mean_action, reference_mean_action)`.
  It is added to the SAC actor loss and vanishes after 200,000 decisions. The
  reference is never used to choose demo actions. This is an engineering adaptation,
  not standard unmodified SAC; it explicitly trades early policy freedom for stability.

An initial 640-step pilot with an unfrozen encoder and shortened Q warmup passed
mechanical checks but collapsed in driving evaluation. It was rejected rather
than launched as the long experiment. The second pilot tests a frozen encoder,
smaller actor updates, and 1,024-step Q warmup; long training uses 15,000 steps.
That frozen-encoder pilot also degraded (selection metric 0.100 versus baseline
0.894), so it was rejected. A third pilot adds temporary action regularization.
Pilot stability is not evidence of eventual superiority or hidden-map performance.

The third pilot completed 2,048 decisions and 512 updates. Its ten fixed-start
evaluations had no stalls: Circle scores 1.5609/1.5513, both collision-free;
Austria 0.5456/1.3581, both ending in collision; the three extra maps still collided.
Selection was 0.8139 versus baseline 0.8938 (91.1%). This is partial retention,
not improvement. A practical continuation gate (at least 75% of baseline selection,
both Circle laps completed, no Circle stalls) permits a long exploratory run.
The run starts from the initialized shared actor, not the degraded pilot weights,
and uses the full 15,000-decision Q warmup. No result here establishes superiority
over the two original PPO experts.

## Artifacts and interpretation

`multitrack_sac_v2.py` contains the revision; `test_multitrack_sac_v2.py` tests stall
termination, selection, replay balance, actor freezing/unfreezing, actual SAC
gradients, and checkpoint loading. Pilot results are under
`runs/multitrack_sac_v2_pilot_anchor/`; previous pilots remain in their own folders.

The long run writes TensorBoard, CSV, per-episode map/noise, baseline and checkpoint
evaluations, best/latest/final weights, replay, status, and a source snapshot.
Twenty-four hours starts after baseline evaluation and includes periodic tests.
Best selection does not automatically replace demo weights. Held-out tracks must
be evaluated separately and must not be used for checkpoint selection.

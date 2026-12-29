# Exploration-distribution and restoration revision

## What the diagnostics establish

The previous 24-hour run completed with 26 actor rollbacks. Its best five-track
selection was 1.27514; reserved Montreal/Plechaty each collided in both evaluation
episodes. It did not demonstrate held-out track generalization.

`diagnose_sac_drift.py` compared the saved best against checkpoint 2,000,000 on
128 retained images per track. Evidence is saved in
`runs/sac_drift_diagnosis_20261219.json`.

| Track | Deterministic action RMSE | Late latent motor/steering std |
|---|---:|---|
| Circle | .000258 | .292 / .501 |
| Austria | .000260 | .254 / .412 |
| Barcelona | .001804 | .257 / .423 |
| Berlin | .002098 | .242 / .390 |
| Torino | .001934 | .229 / .363 |

The original intended exploration std was exp(-3), approximately .0498. Previous
regularization only compared deterministic tanh means: it did not constrain the
learned log-standard-deviation head. Thus tiny mean differences did not imply
similar stochastic behavior during training. These are pre-tanh policy scales,
not environment motor/steering noise standard deviations.

Late Q values preferred late actions on only 43% of the retained Austria states
and 47% of Circle states (mean advantages near zero). Therefore these measurements
do NOT prove Q overestimation is the sole cause. Replay state coverage is limited;
selected two-seed validation can overestimate reliability. Source inspection also
confirms that prior rollback restored actor alone while retaining changed critics,
target critics and recent replay. That is an incomplete restoration of the learner,
though a controlled experiment is needed to measure its causal contribution.

## V4 changes

- Resume the V3 selected best. Preserve its reduced actor learning rate (1e-7)
  rather than silently raising it when starting a new run.
- Set log-std head weights to zero and biases to -3 and freeze that head.
  Deterministic starting controls are preserved; exploratory actions now have
  fixed pre-tanh standard deviation .0498. Low exploration may limit discovering
  new behaviors, so this is a stability tradeoff, not an asserted optimum.
- Keep the existing persistent mean-action regularizer, map weights, fixed starts,
  five-map training, reward, and frozen actor visual encoder.
- Source best has no matching replay snapshot. Start fresh replay with 10,000
  critic-only refill decisions; do not pair it with the latest old replay.
- From now on save a matched best model and best replay together. On rollback,
  restore actor, both critics, targets, actor/critic optimizer states and that replay.
  Refresh the reference, preserve monotonic step/update counters, lower actor LR
  within the existing floor, and perform 5,000 critic-only refill decisions.
- Validate four seed/noise pairs per map: (8100,1x), (8101,3x), (8102,1x), (8103,3x).
  This is still a small reused validation set, not an independent final test.
- Keep per-map preservation floors and periodic rollback; final reserved-map
  evaluation is separate and not used to select checkpoints.

## Tests

`test_multitrack_sac_v4.py` runs 2,048 actual training decisions. It verifies actor
warmup and later updates, unchanged exploration std, finite parameters, and CPU
checkpoint inference. It deliberately modifies actor, critic, target critic and
replay state, restores the saved snapshot, and checks recovery. Results and
fixed-start evaluations live under `runs/multitrack_sac_v4_pilot_final/`.

This changes more than one mechanism, so any improvement cannot be attributed
uniquely to fixed exploration without an ablation. The existing PPO demo models
are not automatically replaced by experimental SAC weights.

Final pilot: Circle 1.5534, four collision-free completed laps; Austria 2.0516,
three of four reached a lap, two episodes collided (one after completing a lap).
Initial four-seed baseline Austria was 2.4393, also three of four reached a lap,
one collision. Overall pilot selection 1.0328 versus baseline 1.1241: no improvement
claim is supported. The long run starts from the original selected best, not the
pilot. Its baseline may reuse the just-completed 20 episodes only after verifying
all actor state tensors and every track/seed/noise combination are identical;
the reused source is recorded in baseline.json. Critic warmup is 10,000 decisions,
longer than the short mechanical test's 512 decisions.

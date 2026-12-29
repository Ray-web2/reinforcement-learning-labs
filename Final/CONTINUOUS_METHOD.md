# Continuous action experiment 2026-12-07

Entry point: `racing_continuous.py`. Original demo scripts and weights are unchanged.

## Method

Separate PPO models for Circle and Austria. Four grayscale frames at 84 x 84,
action repeat 4, V2 progress reward and training-only collision/stall termination.
Normalized Box(-1,1,2) maps motor to [-0.2,0.6] and steering to [-1,1].
The environment, not the client, adds the supplied action noise.

Initialization uses the frozen demo models in `heldout_20261127/models`:
copy the NatureCNN and scalar value head, collect 4096 teacher decision states,
then train a new 256-128-128-2 continuous mean head for 1200 minibatch updates.
Only cached CNN features are used for this supervised stage; PPO subsequently
updates the complete policy. Teacher actions are targets, never fixed replayed
action sequences at demo time. A random 90/10 state split measures fit error,
not independent driving success. Teacher hashes are saved in imitation.json.

PPO uses learning_rate=2.5e-5, n_steps=1024, batch_size=128, n_epochs=5,
gamma=.995, gae_lambda=.95, clip_range=.15, target_kl=.02, ent_coef=0,
log_std_init=-2, seed=73. Initial normalized exploration SD is exp(-2).
Random-start proportions: Circle .15, Austria .10.

## Evaluation and limits

Evaluate the imitation baseline and then every 50000 PPO decisions, using
five grid seeds 1000-1004 and five random seeds 5000-5004. Each episode builds
a fresh physics world; evaluation uses official collision recovery/termination,
without the training wrapper. Save checkpoints, CSV and TensorBoard.
Utility = grid mean + .25 random net progress - .04 grid collisions
- .02 random collisions. This exploratory run has no relative-baseline gate:
best utility is not a certification of safety. No automatic demo promotion.
Final selection needs independent held-out evaluation against the frozen demo.

The 24-hour budget starts after imitation and baseline evaluation and includes
periodic evaluations. Existing discrete runs continue in parallel.
This is not a pure action-space ablation: initialization, actor head, exploration,
motor bound and selection rules also differ. No claim of superiority yet.

## Commands

Use the project's WSL Python environment:
`python racing_continuous.py launch --hours 24`

Standalone continuous client (only after validation):
`python racing_continuous.py client --model /absolute/model.zip --url http://host:port`
The original racing_v2.py client is NOT compatible with these continuous models.

## Validation

`test_continuous.py` checks physical action mapping, exact reward/termination
parity with V2 for movement/collision/stall, repeat timing, and real environment
PPO update plus save/load for both tracks. Passed before launch.

## References

- https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html
- https://stable-baselines3.readthedocs.io/en/v2.3.2/guide/rl_tips.html

SB3 supports Box actions and recommends normalized symmetric action spaces.
The specific transfer, imitation, ranges and hyperparameters here are engineering
choices for this experiment, not parameter settings guaranteed by those sources.

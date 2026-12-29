# Universal multi-track SAC experiment

## Objective and limits

Train one image-only continuous policy on Circle, Austria, Barcelona, Berlin, and Torino. Do not provide track IDs, positions, velocities, or progress to the policy. Montreal and Plechaty are excluded from training and checkpoint selection. These are local generalization proxies, not the unknown competition Hidden map. The practice site's Track 01–20 assets have not been obtained and are not part of this experiment.

This is a practical **SAC + replay random-shift augmentation** baseline inspired by DrQ, not a reproduction of DrQ or DrQ-v2, and not a claim of state-of-the-art racing performance. DreamerV3 and TD-MPC2 are research alternatives; their published results do not establish superiority on this course's environment or on this laptop's budget.

## Implementation

- `multitrack_sac.py`: environment rotation, replay augmentation, one-time multi-expert initialization, SAC training, validation, and universal official-client adapter.
- `test_multitrack_sac.py`: real five-track rotation, shared translation across temporal frames, SAC gradients, serialization and CPU/GPU tolerance tests.
- `multitrack_scenarios/`: generated isolated scenario files using supplied assets and competition camera/vehicle. Official vendor files are unchanged.
- `multitrack_scenarios/audit.json`: successful load/step audit for all seven tracks.

The policy sees 4x84x84 grayscale frames. Every track uses fixed starts. Episode rotation balances the number of starts across the five training tracks (not necessarily equal transition counts). Approximate physical decision duration is 0.08 s: competition dt=.02 repeats four times, original extra tracks dt=.01 repeat eight times. Original per-track physics are retained. Rendering always uses rgb_array_birds_eye.

Action space is Box(-1,1,2), motor then steering. SAC uses a tanh-squashed Gaussian; deterministic evaluation uses its squashed mean. This differs from PPO's clipped Gaussian. The new `UniversalAgent` is required; PPO's loader cannot read SAC weights.

Per physics-step training reward is signed valid progress times approximate track length, minus .02*dt, minus 2 for collision. Progress changes >=.1 or collision give no progress reward. Four seconds without meaningful high-water progress terminates training with an extra -1. Time-limit endings are truncations for correct replay bootstrapping. Lengths 51/94/233/71/59 metres are approximate values displayed on the practice site and only scale reward. This is not the official competition score.

Training noise multipliers 1,2,5 are sampled each episode. Extra independent noise is added so combined motor/steering variance matches the multiplier relative to supplied standard deviations .001/.01. Final clipping may change the distribution near action bounds. Actual demo noise is undisclosed: these are robustness experiments, not an assertion of matching hidden settings.

## Learning

SB3 2.3.2 SAC: learning_rate=1e-4, gamma=.99, tau=.01, batch_size=64, train_freq=4 decisions, gradient_steps=1, automatic entropy initialized .01, target_entropy=-2, seed91. Separate actor/critic NatureCNN encoders with 256 features; 128-128 Tanh MLPs; two Q critics and target network. Replay holds 20,000 transitions, about 1.13 GB for raw observation pairs. Each sampled current and next image receives a random integer shift up to four pixels, consistent across its four temporal channels; inference images are unaugmented.

One-time initialization loads the two existing validated PPO experts, transfers Austria's CNN into encoders, collects 2,048 expert transitions from Circle/Austria, and fits the shared SAC actor to both experts for 800 minibatch updates. Expert transitions seed replay. After this stage there is NO expert routing or continuing imitation loss; all five tracks use one SAC actor and ordinary SAC losses. The training seed and augmentation mean initialization is an experiment, not guaranteed to retain both experts' performance.

## Validation and artifacts

Every 25,000 decisions evaluate five training tracks with fixed starts and seeds7100/7101, default noise, fresh physics world per episode. To enable comparable conservative evaluations on all local maps, collision ends episodes on every map; Austria's score after recovery is therefore not reproduced. Track quality = mean net progress - .5*collision rate; selection = .75*mean(track qualities)+.25*minimum(track qualities). No held-out track enters this score. It still uses normalized progress and does not claim a physical-speed optimum across different track lengths.

Best and latest weights are separate. CSV, TensorBoard, bootstrap provenance, per-track evaluation JSON, and a replay snapshot are saved. The initial 24-hour budget starts after initialization and baseline validation and includes periodic evaluations. Checkpoint selection never replaces the established demo weights automatically.

Use `python multitrack_sac.py evaluate --model PATH --out OUTPUT --heldout` for both reserved maps. Evaluate the final selected model there; do not choose checkpoints by repeatedly tuning on these results.

## References

- DrQ, original SAC + image augmentation implementation: https://github.com/denisyarats/drq
- DrQ-v2 (different DDPG-based algorithm): https://github.com/facebookresearch/drqv2
- Installed SB3 SAC version documentation: https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/sac.html
- DreamerV3: https://www.nature.com/articles/s41586-025-08744-2
- TD-MPC2: https://www.tdmpc2.com/
- Racecar Gym original maps: https://github.com/axelbr/racecar_gym

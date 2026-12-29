# Full motor continuous PPO experiment

Entry point: `racing_continuous_full_motor.py`. Both controls use the environment's full [-1, 1] range. Existing restricted-motor code and demo files are unchanged. The previous two training workers were gracefully interrupted and saved checkpoints after concurrent baseline evaluation exhausted WSL memory; their best models remain available. Austria baseline was restarted after freeing resources.

Initialization snapshots each current continuous best model. Transform the motor mean head by W'=0.4W and b'=0.4b+0.2; transform motor log standard deviation by adding log(0.4). This preserves the unsaturated physical Gaussian, not the old clipped distribution. Previously clipped actions may change, so each starting model receives a fresh ten-episode evaluation. Adam moments are cleared after coordinate conversion. There is no teacher collection, imitation loss, or repeated imitation in this experiment.

Continue PPO at the source learning rate (2.5e-5), with unchanged image stack, repeat, reward, mixed starts, and validation utility. Seed 76. Each track trains for 24 hours after its baseline evaluation, including periodic evaluation time. Every 50,000 decisions evaluate five fixed-start and five random-start episodes in fresh worlds. Keep the best utility checkpoint, without automatically replacing demo models. Extending motor bounds can increase speed, reverse behavior, collisions, and recovery penalties; superiority must be measured, not assumed.

Tests: `test_full_motor.py` verifies high motor controls reach the environment, repeat timing, transformed output means/standard deviations, checkpoint persistence, and actual PPO updates on both tracks.

Use this module's client/evaluate commands for these models. The original restricted-motor client would apply the wrong action mapping.

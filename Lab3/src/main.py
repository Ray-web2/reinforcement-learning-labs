from ppo_agent_atari import AtariPPOAgent

import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--steps', type=int, default=10000000)
    parser.add_argument('--rollout', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--logdir', default='runs/enduro')
    parser.add_argument('--checkpoint')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--video-dir')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--hours', type=float, default=0, help='Wall-clock training budget; 0 disables')
    parser.add_argument('--acceleration-prior', action='store_true')
    parser.add_argument('--entropy-coefficient', type=float, default=0.01)
    parser.add_argument('--learning-rate', type=float, default=2.5e-4)
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('learning-rate must be finite and positive')
    if not np.isfinite(args.entropy_coefficient) or args.entropy_coefficient < 0:
        parser.error('entropy-coefficient must be finite and nonnegative')
    if args.steps < 1 or args.rollout < 1 or args.episodes < 1 or args.hours < 0:
        parser.error("steps, rollout and episodes must be positive; hours must be nonnegative")
    if args.mode == 'eval' and not args.checkpoint:
        parser.error("--mode eval requires --checkpoint")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = {
        "gpu": not args.cpu,
        "training_steps": args.steps,
        "update_sample_count": args.rollout,
        "discount_factor_gamma": 0.99,
        "discount_factor_lambda": 0.95,
        "clip_epsilon": 0.2,
        "max_gradient_norm": 0.5,
        "batch_size": 128,
        "logdir": args.logdir,
        "update_ppo_epoch": 3,
        "learning_rate": args.learning_rate,
        "value_coefficient": 0.5,
        "entropy_coefficient": args.entropy_coefficient,
        "record_eval_checkpoints": args.mode == 'train',
        "horizon": 128,
        "env_id": 'ALE/Enduro-v5',
        "eval_interval": 20,
        "eval_episode": args.episodes,
        "seed": args.seed,
        "max_seconds": args.hours * 3600,
        "acceleration_prior": args.acceleration_prior,
    }
    agent = AtariPPOAgent(config)
    Path(args.logdir).mkdir(parents=True, exist_ok=True)
    Path(args.logdir, 'config.json').write_text(json.dumps(config, indent=2))
    print(f'Device: {agent.device}', flush=True)
    try:
        if args.checkpoint:
            agent.load(args.checkpoint)
        if args.mode == 'train':
            print(f"Effective learning rate: {agent.optim.param_groups[0]['lr']}; entropy coefficient: {agent.entropy_coefficient}", flush=True)
            agent.writer.add_scalar('Train/Learning Rate', agent.optim.param_groups[0]['lr'], agent.total_time_step)
            agent.writer.add_scalar('Train/Entropy Coefficient', agent.entropy_coefficient, agent.total_time_step)
            agent.train()
        else:
            if not args.checkpoint:
                parser.error('--mode eval requires --checkpoint')
            score = agent.evaluate(args.episodes, args.video_dir)
            result = {'mean_reward': score, 'episodes': agent.last_evaluation, 'training_steps': agent.total_time_step,
                      'checkpoint': str(Path(args.checkpoint).resolve())}
            Path(args.logdir, 'evaluation.json').write_text(json.dumps(result, indent=2))
            print(f'Mean reward: {score}', flush=True)
    finally:
        agent.close()




"""Image-only PPO baseline for the supplied 2026 racing competition."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor' / 'final_project_env'
sys.path.insert(0, str(VENDOR))

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

SCENARIOS = {'circle': 'circle_cw_competition_collisionStop', 'austria': 'austria_competition'}


def score(info):
    return float(info['lap'] + info['progress'] - 1)


class TrainingReward(gym.Wrapper):
    """Signed progress, suppress recovery jumps, and penalize collisions.

    Ground truth is used ONLY to compute training reward, never as policy input.
    """
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous = score(info)
        self.penalties = len(info.get('collision_penalties', []))
        self.last_action = np.zeros(2, dtype=np.float32)
        return obs, info

    def step(self, action):
        obs, original, terminated, truncated, info = self.env.step(action)
        current = score(info)
        penalties = len(info.get('collision_penalties', []))
        collision = bool(info.get('wall_collision', False)) or penalties > self.penalties
        delta = current - self.previous #前進多少
        # No reward for teleportation/recovery or discontinuous lap counters.
        progress = 0.0 if collision or abs(delta) > 0.1 else delta
        reward = 100.0 * progress - float(collision) - 0.001
        reward -= 0.01 * float(np.square(np.asarray(action) - self.last_action).sum())
        self.previous, self.penalties = current, penalties
        self.last_action = np.asarray(action).copy()
        return obs, reward, bool(terminated), bool(truncated), info


def make_env(track, reward='raw'):
    # Vendor assets include relative paths; use the exact supplied environment.
    os.chdir(VENDOR)
    from racecar_gym.env import RaceEnv
    env = RaceEnv(scenario=SCENARIOS[track], render_mode='rgb_array_birds_eye',
                  reset_when_collision=track == 'austria')
    return TrainingReward(env) if reward == 'shaped' else env


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)  # Vendor action noise uses global NumPy RNG.
    torch.manual_seed(seed)


def close_env(env):
    env.close()
    # The supplied RaceEnv.close inherits Gym's no-op. One env per process.
    import pybullet
    if pybullet.isConnected():
        pybullet.disconnect()


def train(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    resume = str(Path(args.resume).resolve()) if args.resume else None
    seed_all(args.seed)
    env = Monitor(make_env(args.track, args.reward), str(out / 'monitor.csv'))
    config = vars(args).copy()
    config.update(observation='uint8 CHW 3x128x128', action='motor,steering [-1,1]',
                  torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                  world_source_sha256=hashlib.sha256((VENDOR / 'racecar_gym/bullet/world.py').read_bytes()).hexdigest())
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    if resume:
        model = PPO.load(resume, env=env, device=args.device)
    else:
        model = PPO('CnnPolicy', env, learning_rate=3e-4, n_steps=args.rollout,
                    batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                    ent_coef=0.01, policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256)),
                    seed=args.seed, device=args.device, verbose=1)
    model.set_logger(configure(str(out), ['stdout', 'csv', 'tensorboard']))
    callback = CheckpointCallback(save_freq=max(args.rollout, 10000), save_path=str(out / 'checkpoints'))
    try:
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=not bool(resume))
    finally:
        model.save(str(out / 'final_model'))
        close_env(env)


def evaluate(args):
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(Path(args.model).resolve()), device=args.device) if args.model else None
    env = make_env(args.track)
    rows = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            seed_all(seed)
            env.action_space.seed(seed)
            obs, info = env.reset(seed=seed, options={'mode': args.start})
            total, steps, infer_time = 0.0, 0, 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                begin = time.perf_counter()
                action = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
                infer_time += time.perf_counter() - begin
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
            rows.append(dict(track=args.track, policy=args.model or 'random', seed=seed,
                             start=args.start, score=score(info), env_time=float(info['time']),
                             steps=steps, raw_reward=total,
                             recovery_count=len(info.get('collision_penalties', [])),
                             final_wall_collision=bool(info.get('wall_collision', False)),
                             inference_seconds=infer_time,
                             terminated=bool(terminated), truncated=bool(truncated)))
            print(json.dumps(rows[-1]), flush=True)
            with output.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    finally:
        close_env(env)


def connect(agent, url, timeout=30):
    import requests
    with requests.Session() as session:
        while True:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            if data.get('error'):
                raise RuntimeError(data['error'])
            if data.get('terminal'):
                return
            obs = np.asarray(data['observation'], dtype=np.uint8)
            if obs.shape != (3, 128, 128):
                raise ValueError(f'Unexpected observation shape: {obs.shape}')
            action = np.asarray(agent.predict(obs, deterministic=True)[0], dtype=np.float32)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError('Invalid model action')
            response = session.post(url, json={'action': np.clip(action, -1, 1).tolist()}, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            if data.get('error'):
                raise RuntimeError(data['error'])
            if data['terminal']:
                print('Episode finished.')
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train_p = sub.add_parser('train')
    train_p.add_argument('--track', choices=SCENARIOS, required=True)
    train_p.add_argument('--reward', choices=['raw', 'shaped'], default='shaped')
    train_p.add_argument('--steps', type=int, default=1000000)
    train_p.add_argument('--rollout', type=int, default=1024)
    train_p.add_argument('--out', required=True)
    train_p.add_argument('--resume')
    eval_p = sub.add_parser('evaluate')
    eval_p.add_argument('--track', choices=SCENARIOS, required=True)
    eval_p.add_argument('--model', help='Omit to evaluate a random baseline')
    eval_p.add_argument('--episodes', type=int, default=5)
    eval_p.add_argument('--start', choices=['grid', 'random'], default='grid')
    eval_p.add_argument('--out', required=True)
    client_p = sub.add_parser('client')
    client_p.add_argument('--model', required=True)
    client_p.add_argument('--url', required=True)
    for p in [train_p, eval_p, client_p]:
        p.add_argument('--device', default='auto')
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == 'train':
        if args.rollout < 64 or args.rollout % 64 or args.steps <= 0:
            parser.error('--rollout must be a positive multiple of 64; --steps must be positive')
        train(args)
    elif args.command == 'evaluate':
        if args.episodes <= 0:
            parser.error('--episodes must be positive')
        evaluate(args)
    else:
        model = PPO.load(args.model, device=args.device)
        # Warm up outside the server's observation-to-action timer.
        model.predict(np.zeros((3, 128, 128), dtype=np.uint8), deterministic=True)
        connect(model, args.url)


if __name__ == '__main__':
    main()

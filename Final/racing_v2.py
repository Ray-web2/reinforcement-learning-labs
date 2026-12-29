"""PPO v2: discrete controls, visual history, train-only collision/stall resets."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import cv2
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from racing import ROOT, VENDOR, make_env, close_env, seed_all, score, connect

# A learned categorical policy chooses one control pair; no hand-coded steering.
ACTIONS = np.array([(m, s) for m in [0.05, 0.15, 0.35]
                    for s in [-1., -.65, -.3, 0., .3, .65, 1.]] +
                   [(-.2, s) for s in [-.65, 0., .65]], dtype=np.float32)
REPEAT = 4


class Vision:
    def __init__(self):
        self.frames = deque(maxlen=4)

    def update(self, obs, reset=False):
        gray = cv2.cvtColor(np.asarray(obs).transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        if reset or not self.frames:
            self.frames.clear()
            self.frames.extend([frame.copy() for _ in range(4)])
        else:
            self.frames.append(frame)
        return np.stack(self.frames)


class VisualRace(gym.Wrapper):
    def __init__(self, env, training=False):
        super().__init__(env)
        self.training = training
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.vision = Vision()
        self.total_frames = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous = self.high_water = score(info)
        self.penalties = len(info.get('collision_penalties', []))
        self.stall_frames = 0
        return self.vision.update(obs, reset=True), info

    def step(self, action):
        action = ACTIONS[int(action)]
        reward = 0.
        for _ in range(REPEAT):
            obs, raw, terminated, truncated, info = self.env.step(action)
            self.total_frames += 1
            current = score(info)
            penalties = len(info.get('collision_penalties', []))
            collision = bool(info.get('wall_collision', False)) or penalties > self.penalties
            delta = current - self.previous
            if self.training:
                progress = delta if not collision and abs(delta) < .1 else 0.
                reward += 300. * progress - .002 - 2. * float(collision)
                #stall detection
                if current > self.high_water + .0005:
                    self.high_water = current
                    self.stall_frames = 0
                else:
                    self.stall_frames += 1
                # These are terminal conditions of the training curriculum only.
                if collision or self.stall_frames >= 200:
                    terminated = True
                    info['training_end'] = 'collision' if collision else 'stall'
                    if not collision:
                        reward -= 2.
            else:
                reward += float(raw)
            self.previous, self.penalties = current, penalties
            if terminated or truncated:
                break
        return self.vision.update(obs), reward, bool(terminated), bool(truncated), info


class ServerAgent:
    """Exactly matches the frame sampling and action repeat used by VisualRace."""
    def __init__(self, model):
        self.model = model
        self.vision = Vision()
        self.step = 0
        self.action = None

    def predict(self, obs, deterministic=True):
        if self.step % REPEAT == 0:
            stacked = self.vision.update(obs, reset=self.step == 0)
            index, _ = self.model.predict(stacked, deterministic=deterministic)
            self.action = ACTIONS[int(index)].copy()
        self.step += 1
        return self.action.copy(), None


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(path)


class Validation(BaseCallback):
    def __init__(self, out, track, every, target, hours=None, initial_best=None, offset=0):
        super().__init__()
        self.out, self.track, self.every, self.target = out, track, every, target
        self.next_eval = offset + every
        self.best = initial_best if initial_best is not None else -float('inf')
        self.deadline = time.time() + hours * 3600 if hours else None
        self.offset = offset
        self.stop_reason = None

    def status(self, phase, **extra):
        atomic_json(self.out / 'status.json', dict(phase=phase, track=self.track,
            decision_steps=self.num_timesteps, target_decisions=self.target,
            added_decision_steps=self.num_timesteps-self.offset,
            deadline_utc=datetime.fromtimestamp(self.deadline, timezone.utc).isoformat() if self.deadline else None,
            stop_reason=self.stop_reason,
            environment_frames=self.training_env.get_attr('total_frames')[0],
            best_validation_score=self.best if np.isfinite(self.best) else None, **extra))

    def _on_step(self):
        if self.deadline and time.time() >= self.deadline:
            self.stop_reason = 'wall_time_limit'
            return False
        if self.n_calls % 2048 == 0:
            self.status('training')
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.every
        stem = f'checkpoint_{self.num_timesteps:07d}'
        self.model.save(str(self.out / stem))
        self.status('evaluating')
        result = self.out / f'{stem}_eval.csv'
        with (self.out / f'{stem}_eval.log').open('w') as log:
            try:
                subprocess.run([sys.executable, str(ROOT / 'racing_v2.py'), 'evaluate',
                    '--track', self.track, '--model', str(self.out / f'{stem}.zip'),
                    '--episodes', '5', '--seed', '1000', '--out', str(result)],
                    stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT,
                    timeout=max(.1,self.deadline-time.time()) if self.deadline else None)
            except subprocess.TimeoutExpired:
                self.stop_reason = 'wall_time_limit_during_validation'
                return False
        with result.open() as f:
            rows = list(csv.DictReader(f))
        mean = float(np.mean([float(r['score']) for r in rows]))
        self.logger.record('eval/official_score_mean', mean)
        self.logger.record('eval/collision_fraction', np.mean([int(r['collision_ever']) for r in rows]))
        self.logger.record('eval/stationary_fraction', np.mean([float(r['stationary_fraction']) for r in rows]))
        self.logger.dump(self.num_timesteps)
        if mean > self.best:
            self.best = mean
            # SB3 saves content directly, avoiding cross-filesystem metadata copy.
            self.model.save(str(self.out / 'best_model'))
        self.status('training', last_validation_score=mean)
        return True


def evaluate(args):
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(Path(args.model).resolve()), device=args.device)
    seed_all(args.seed)
    env = make_env(args.track)
    rows = []
    try:
        for episode in range(args.episodes):
            seed_all(args.seed + episode)
            obs, info = env.reset(seed=args.seed + episode)
            initial_lap = int(info['lap'])
            agent = ServerAgent(model)
            done = False
            count = stationary = 0
            collision_ever = False
            first_collision_time = None
            first_lap_time = None
            actions = []
            while not done:
                action, _ = agent.predict(obs)
                actions.append(action.tolist())
                obs, _, terminated, truncated, info = env.step(action)
                count += 1
                stationary += float(np.linalg.norm(info['velocity'][:3])) < .05
                collided = bool(info.get('wall_collision', False)) or len(info.get('collision_penalties', [])) > 0
                if collided and not collision_ever:
                    first_collision_time = float(info['time'])
                collision_ever |= collided
                if int(info['lap']) > initial_lap and first_lap_time is None:
                    first_lap_time = float(info['time'])
                done = terminated or truncated
            rows.append(dict(track=args.track, seed=args.seed+episode, score=score(info),
                env_time=float(info['time']), frames=count, collision_ever=int(collision_ever),
                recovery_count=len(info.get('collision_penalties', [])),
                first_collision_time=first_collision_time, first_lap_time=first_lap_time,
                stationary_fraction=stationary/count, distinct_controls=len(set(map(tuple,actions)))))
            print(json.dumps(rows[-1]), flush=True)
            with output.open('w', newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    finally:
        close_env(env)


def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    resume=str(Path(args.resume).resolve()) if args.resume else None
    seed_all(args.seed)
    env=Monitor(VisualRace(make_env(args.track),training=True),str(out/'monitor.csv'))
    config=dict(vars(args), action_table=ACTIONS.tolist(), repeat=REPEAT,
        image_shape=[4,84,84],world_sha256=hashlib.sha256((VENDOR/'racecar_gym/bullet/world.py').read_bytes()).hexdigest())
    atomic_json(out/'config.json',config)
    if resume:
        model=PPO.load(resume,env=env,device=args.device)
        model.save(str(out/'starting_model'))
        model.save(str(out/'best_model'))
    else:
        model=PPO('CnnPolicy',env,learning_rate=1e-4,n_steps=1024,batch_size=128,
            n_epochs=5,gamma=.995,gae_lambda=.95,clip_range=.15,target_kl=.02,
            ent_coef=.02,policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256)),
            seed=args.seed,device=args.device,verbose=1)
    model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
    callback=Validation(out,args.track,args.eval_every,args.steps,args.hours,args.initial_best,
                        model.num_timesteps if resume else 0)
    try:
        model.learn(total_timesteps=args.steps,callback=callback,reset_num_timesteps=not bool(resume))
        model.save(str(out/'final_model'))
        callback.status('completed')
    except BaseException as error:
        model.save(str(out/'interrupted_model'))
        callback.status('failed',error=repr(error))
        raise
    finally:
        close_env(env)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate','client'])
    p.add_argument('--track',choices=['circle','austria'],default='circle')
    p.add_argument('--out',default='runs/v2')
    p.add_argument('--model')
    p.add_argument('--url')
    p.add_argument('--steps',type=int,default=500000)
    p.add_argument('--resume')
    p.add_argument('--hours',type=float)
    p.add_argument('--initial-best',type=float)
    p.add_argument('--eval-every',type=int,default=25000)
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    args=p.parse_args();torch.set_num_threads(2)
    if args.command=='train':
        if args.steps<=0 or args.eval_every<=0:p.error('steps/eval-every must be positive')
        if args.hours is not None and args.hours<=0:p.error('hours must be positive')
        train(args)
    elif args.command=='evaluate':
        if not args.model or args.episodes<=0:p.error('model and positive episodes required')
        evaluate(args)
    else:
        if not args.model or not args.url:p.error('model and url required')
        model=PPO.load(args.model,device=args.device)
        model.predict(np.zeros((4,84,84),np.uint8))
        connect(ServerAgent(model),args.url)


if __name__=='__main__':main()

"""Full-motor continuous PPO experiment: affine transfer then online RL.

Policy input is image history only. Training reward and termination match V2.
Full motor and steering [-1,1]. Resume continuous weights without imitation.
This is a new experiment, not a pure action-space ablation or a demo replacement.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from racing import ROOT, make_env, close_env, seed_all, score, connect
from racing_v2 import Vision, REPEAT, ACTIONS, atomic_json
from racing_v3 import summarize, utility
from stable_baselines3.common.callbacks import BaseCallback


def decode(action):
    a = np.asarray(action, dtype=np.float32)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError('Expected two finite normalized controls')
    a = np.clip(a, -1, 1)
    return a.copy()


def encode(action):
    return np.asarray(action, dtype=np.float32).copy()


class ContinuousRace(gym.Wrapper):
    def __init__(self, env, probability=0., seed=73):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0,255,(4,84,84),np.uint8)
        self.action_space = gym.spaces.Box(-1.,1.,(2,),np.float32)
        self.vision = Vision()
        self.rng = np.random.default_rng(seed)
        self.probability = probability

    def reset(self, **kwargs):
        options = dict(kwargs.pop('options', {}) or {})
        options.setdefault('mode', 'random' if self.rng.random()<self.probability else 'grid')
        obs, info = self.env.reset(options=options, **kwargs)
        self.previous = self.high_water = score(info)
        self.penalties = len(info.get('collision_penalties', []))
        self.stall_frames = 0
        return self.vision.update(obs, reset=True), info

    def step(self, action):
        action = decode(action)
        reward = 0.
        for _ in range(REPEAT):
            obs, _, terminated, truncated, info = self.env.step(action)
            current = score(info)
            penalties = len(info.get('collision_penalties', []))
            collision = bool(info.get('wall_collision',False)) or penalties>self.penalties
            delta = current-self.previous
            progress = delta if not collision and abs(delta)<.1 else 0.
            reward += 300.*progress-.002-2.*float(collision)
            if current>self.high_water+.0005:
                self.high_water=current;self.stall_frames=0
            else:
                self.stall_frames+=1
            if collision or self.stall_frames>=200:
                terminated=True
                info['training_end']='collision' if collision else 'stall'
                if not collision:reward-=2.
            self.previous,self.penalties=current,penalties
            if terminated or truncated:break
        return self.vision.update(obs),reward,bool(terminated),bool(truncated),info


class ContinuousAgent:
    def __init__(self,model):
        self.model=model;self.vision=Vision();self.step=0;self.action=None

    def predict(self,obs,deterministic=True):
        if self.step%REPEAT==0:
            stacked=self.vision.update(obs,reset=self.step==0)
            action,_=self.model.predict(stacked,deterministic=deterministic)
            self.action=decode(action)
        self.step+=1
        return self.action.copy(),None


def evaluate(track,model_path,out):
    model=PPO.load(model_path,device='cpu');rows=[]
    for mode,start in [('grid',1000),('random',5000)]:
        for seed in range(start,start+5):
            seed_all(seed);env=make_env(track)
            try:
                obs,info=env.reset(seed=seed,options={'mode':mode})
                initial=score(info);agent=ContinuousAgent(model);hit=False;clean=0.
                while True:
                    action,_=agent.predict(obs)
                    obs,_,t,tr,info=env.step(action)
                    hit |= bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
                    if not hit:clean=max(clean,score(info)-initial)
                    if t or tr:break
                rows.append(dict(mode=mode,seed=seed,score=score(info),net_progress=score(info)-initial,
                    collision=int(hit),clean_full_lap=int(clean>=1),clean_two_laps=int(clean>=2)))
                print(json.dumps(rows[-1]),flush=True)
            finally:close_env(env)
    result=summarize(rows)
    for mode in ('grid','random'):
        for key in ('clean_full_lap','clean_two_laps'):
            result[mode][key]=sum(r[key] for r in rows if r['mode']==mode)
    atomic_json(out,dict(summary=result,episodes=rows,protocol='fresh world per episode; official termination'))


def fresh_eval(track,model,out,deadline=None):
    with out.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'evaluate','--track',track,
            '--model',str(model),'--out',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
            check=True,timeout=max(.1,deadline-time.time()) if deadline else None)
    return json.loads(out.read_text())['summary']


class Checkpoints(BaseCallback):
    def __init__(self,out,track,hours,baseline,offset=0):
        super().__init__();self.out=out;self.track=track;self.deadline=time.time()+hours*3600
        self.offset=offset;self.next_eval=offset+50000;self.best=utility(baseline)

    def status(self,state,**extra):
        atomic_json(self.out/'status.json',dict(state=state,decision_steps=self.num_timesteps,
            added_steps=self.num_timesteps-self.offset,
            deadline_unix=self.deadline,best_utility=self.best,**extra))

    def _on_step(self):
        if time.time()>=self.deadline:return False
        if self.n_calls%1024==0:self.status('training')
        if self.num_timesteps<self.next_eval:return True
        self.next_eval+=50000;path=self.out/f'checkpoint_{self.num_timesteps}.zip';self.model.save(path)
        self.status('evaluating')
        try:result=fresh_eval(self.track,path,path.with_suffix('.json'),self.deadline)
        except subprocess.TimeoutExpired:return False
        value=utility(result)
        for mode in ('grid','random'):
            for key,val in result[mode].items():self.logger.record(f'eval/{mode}_{key}',val)
        self.logger.dump(self.num_timesteps)
        # Exploratory run: no relative floor against a weak imitation baseline.
        # Candidates are NOT auto-promoted to demo; keep all checkpoints for review.
        if value>self.best+.005:
            self.best=value;self.model.save(self.out/'best_model.zip');atomic_json(self.out/'best_metrics.json',result)
        self.status('training',validation=result)
        return True


def convert_policy(model):
    # Old physical motor mean: .2 + .4 * old normalized mean.
    # Preserve the unsaturated Gaussian in physical units, then remove old clipping.
    with torch.no_grad():
        model.policy.action_net.weight[0].mul_(.4)
        model.policy.action_net.bias[0].mul_(.4).add_(.2)
        model.policy.log_std[0].add_(float(np.log(.4)))
    # Old Adam moments use the old parameter coordinates.
    model.policy.optimizer.state.clear()
    model.motor_mapping = 'full_identity_v1'


def train(args):
    out=Path(args.out).resolve();seed_all(args.seed)
    env=Monitor(ContinuousRace(make_env(args.track),.15 if args.track=='circle' else .1,seed=args.seed),str(out/'monitor.csv'))
    model=None
    try:
        model=PPO.load(out/'source_model.zip',env=env,device='cuda')
        if getattr(model,'motor_mapping',None):
            raise ValueError('Expected original restricted-motor source; refusing double conversion')
        convert_policy(model);model.set_random_seed(args.seed)
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        atomic_json(out/'config.json',dict(track=args.track,hours=args.hours,seed=args.seed,
            physical_motor=[-1,1],physical_steering=[-1,1],learning_rate=model.learning_rate,
            initialization='continuous best policy; affine motor head/std conversion; optimizer reset; NO imitation',
            caveat='Unclipping changes actions outside old bounds; baseline must be measured anew',
            random_start_probability=.15 if args.track=='circle' else .1))
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=fresh_eval(args.track,out/'starting_model.zip',out/'baseline.json')
        atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Checkpoints(out,args.track,args.hours,baseline,offset=model.num_timesteps)
        model.learn(total_timesteps=args.steps,callback=callback,reset_num_timesteps=False)
        model.save(out/'final_model.zip');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc)))
        raise
    finally:close_env(env)


def launch(args):
    import shutil
    source=Path(args.source).resolve()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/f'continuous_full_motor_{stamp}';out.mkdir();jobs=[];sources={}
    for track in ('circle','austria'):
        folder=out/track;folder.mkdir()
        path=source/track/'best_model.zip'
        # Snapshot active run safely; reject a concurrent save.
        for attempt in range(5):
            data=path.read_bytes()
            if hashlib.sha256(data).digest()==hashlib.sha256(path.read_bytes()).digest():
                import io,zipfile
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    assert archive.testzip() is None
                (folder/'source_model.zip').write_bytes(data)
                break
        else:raise RuntimeError('Source model changed while snapshotting')
        sources[track]=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())
        atomic_json(folder/'status.json',dict(state='starting'))
    shutil.copyfile(Path(__file__).resolve(),out/'racing_continuous_full_motor.py')
    atomic_json(out/'manifest.json',dict(sources=sources,hours=args.hours,seed=args.seed,
        note='Independent full motor experiment; existing training and demo preserved'))
    for track in ('circle','austria'):
        with (out/f'{track}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'train','--track',track,
                '--out',str(out/track),'--hours',str(args.hours),'--seed',str(args.seed)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(track=track,pid=proc.pid))
    atomic_json(out/'launch.json',dict(jobs=jobs));print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate','client','launch'])
    p.add_argument('--track',choices=['circle','austria']);p.add_argument('--model');p.add_argument('--out')
    p.add_argument('--url');p.add_argument('--source');p.add_argument('--hours',type=float,default=24)
    p.add_argument('--seed',type=int,default=76);p.add_argument('--steps',type=int,default=1000000000)
    args=p.parse_args();torch.set_num_threads(2)
    if args.hours<=0:p.error('hours must be positive')
    if args.command=='train':train(args)
    elif args.command=='evaluate':evaluate(args.track,args.model,Path(args.out).resolve())
    elif args.command=='client':connect(ContinuousAgent(PPO.load(args.model,device='cpu')),args.url)
    else:launch(args)

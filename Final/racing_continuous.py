"""Continuous PPO: teacher feature transfer + action imitation, then online RL.

Policy input is image history only. Training reward and termination match V2.
Normalized motor is mapped to [-0.2, 0.6]; steering to [-1, 1].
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
    return np.array([.2 + .4*a[0], a[1]], dtype=np.float32)


def encode(action):
    return np.array([(action[0]-.2)/.4, action[1]], dtype=np.float32)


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


def initialize(model,env,teacher_path,out,samples=4096):
    teacher=PPO.load(teacher_path,device='cuda')
    model.policy.features_extractor.load_state_dict(teacher.policy.features_extractor.state_dict())
    model.policy.value_net.load_state_dict(teacher.policy.value_net.state_dict())
    teacher.policy.set_training_mode(False)
    features=[];targets=[];obs,_=env.reset(seed=73)
    for i in range(samples):
        with torch.no_grad():
            tensor,_=teacher.policy.obs_to_tensor(obs)
            features.append(teacher.policy.extract_features(tensor).cpu())
            index,_=teacher.predict(obs,deterministic=True)
        action=encode(ACTIONS[int(index)]);targets.append(action)
        obs,_,t,tr,_=env.step(action)
        if t or tr:obs,_=env.reset()
        if (i+1)%512==0:atomic_json(out/'status.json',dict(state='collecting_teacher',samples=i+1))
    x=torch.cat(features).to(model.device);y=torch.as_tensor(np.stack(targets),device=model.device)
    order=torch.randperm(len(x),device=model.device);cut=int(.9*len(x));train=order[:cut];valid=order[cut:]
    params=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    opt=torch.optim.Adam(params,lr=1e-3)
    for i in range(1200):
        batch=train[torch.randint(len(train),(256,),device=model.device)]
        pred=model.policy.action_net(model.policy.mlp_extractor.forward_actor(x[batch]))
        loss=(pred-y[batch]).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        pred=model.policy.action_net(model.policy.mlp_extractor.forward_actor(x[valid]))
        mse=(pred-y[valid]).square().mean().item()
    atomic_json(out/'imitation.json',dict(samples=samples,gradient_updates=1200,
        validation_action_mse=mse,validation_note='random state split, not independent driving evaluation',
        teacher=str(teacher_path),teacher_sha256=hashlib.sha256(teacher_path.read_bytes()).hexdigest()))
    model.policy.optimizer.state.clear()
    del teacher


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


def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    teacher=Path(args.model).resolve();seed_all(73)
    env=Monitor(ContinuousRace(make_env(args.track),.15 if args.track=='circle' else .1),str(out/'monitor.csv'))
    model=None;callback=None
    try:
        model=PPO('CnnPolicy',env,learning_rate=2.5e-5,n_steps=1024,batch_size=128,n_epochs=5,
            gamma=.995,gae_lambda=.95,clip_range=.15,target_kl=.02,ent_coef=0.,seed=73,device='cuda',verbose=1,
            policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256),net_arch=dict(pi=[128,128],vf=[]),
                log_std_init=-2.))
        atomic_json(out/'config.json',dict(track=args.track,hours=args.hours,teacher=str(teacher),
            action_space='Box(-1,1,2)',physical_motor=[-.2,.6],physical_steering=[-1,1],
            reward='V2 unchanged',repeat=REPEAT,learning_rate=2.5e-5,entropy=0.,seed=73,
            initialization='teacher CNN+critic transfer and supervised action head fit',
            comparison='not a pure action-space ablation; imitation and policy head also differ'))
        initialize(model,env,teacher,out,args.samples)
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=fresh_eval(args.track,out/'starting_model.zip',out/'baseline.json')
        atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Checkpoints(out,args.track,args.hours,baseline)
        model.learn(total_timesteps=args.steps,callback=callback)
        model.save(out/'final_model.zip');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)))
        raise
    finally:close_env(env)


def launch(args):
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/f'continuous24_{stamp}';out.mkdir();jobs=[]
    for track in ('circle','austria'):
        teacher=ROOT/'heldout_20261127/models'/f'{track}_new.zip'
        with (out/f'{track}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'train','--track',track,
                '--model',str(teacher),'--out',str(out/track),'--hours',str(args.hours)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(track=track,pid=proc.pid))
    atomic_json(out/'launch.json',dict(jobs=jobs,hours=args.hours));print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate','client','launch'])
    p.add_argument('--track',choices=['circle','austria']);p.add_argument('--model');p.add_argument('--out')
    p.add_argument('--url');p.add_argument('--hours',type=float,default=24)
    p.add_argument('--steps',type=int,default=1000000000);p.add_argument('--samples',type=int,default=4096)
    args=p.parse_args();torch.set_num_threads(2)
    if args.command=='train':train(args)
    elif args.command=='evaluate':evaluate(args.track,args.model,Path(args.out).resolve())
    elif args.command=='client':connect(ContinuousAgent(PPO.load(args.model,device='cpu')),args.url)
    else:launch(args)

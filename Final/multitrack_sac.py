"""One image-only SAC policy across tracks, with replay random-shift augmentation.

Engineering baseline inspired by DrQ; NOT an exact DrQ/DrQ-v2 reproduction.
Fixed starts; no track ID/privileged state in the policy input. Existing demo untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from racing import ROOT, VENDOR, seed_all, score, close_env
from racing_v2 import Vision, atomic_json

TRAIN_TRACKS=('circle','austria','barcelona','berlin','torino')
HELDOUT_TRACKS=('montreal','plechaty')
WORLDS=dict(circle='circle_cw_competition',austria='austria_competition',
            barcelona='barcelona',berlin='berlin',torino='torino',montreal='montreal',plechaty='plechaty')
# Public practice UI track lengths, approximate. Only used to scale train reward.
LENGTHS=dict(circle=51.,austria=94.,barcelona=233.,berlin=71.,torino=59.)

def prepare_scenarios():
    directory=ROOT/'multitrack_scenarios';directory.mkdir(exist_ok=True)
    template=yaml.safe_load((VENDOR/'scenarios/austria_competition_collisionStop.yml').read_text())
    for track,world in WORLDS.items():
        spec=json.loads(json.dumps(template));spec['world']['name']=world
        spec['world']['rendering']=False
        params=spec['agents'][0]['task']['params']
        params['time_limit']=25. if track=='circle' else 100.
        path=directory/f'{track}.yml'
        path.write_text(yaml.safe_dump(spec,sort_keys=False))
    return directory

def raw_env(track):
    from racecar_gym.env import RaceEnv
    directory=ROOT/'multitrack_scenarios'
    name=f'Universal_{track}'
    env_id=f'SingleAgent{name}-v0'
    if env_id not in gym.registry:
        gym.register(env_id,entry_point='racecar_gym.envs.gym_api:SingleAgentRaceEnv',
            kwargs={'scenario':str(directory/f'{track}.yml')})
    os.chdir(VENDOR)
    return RaceEnv(scenario=name,render_mode='rgb_array_birds_eye',reset_when_collision=False)

class MultiTrackRace(gym.Env):
    observation_space=gym.spaces.Box(0,255,(4,84,84),np.uint8)
    action_space=gym.spaces.Box(-1.,1.,(2,),np.float32)
    def __init__(self,tracks=TRAIN_TRACKS,training=True,seed=91):
        self.tracks=tuple(tracks);self.training=training;self.rng=np.random.default_rng(seed)
        self.episode=0;self.env=None;self.vision=Vision();self.track=None
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        track=self.tracks[self.episode%len(self.tracks)];self.episode+=1
        if self.env is not None:
            close_env(self.env);self.env=None
        self.track=track;self.env=raw_env(track)
        # Keep official physics; extra tracks use dt=.01, competition tracks dt=.02.
        self.dt=self.env.env.unwrapped._scenario.world._config.time_step
        self.repeat=int(round(.08/self.dt))
        if seed is not None:seed_all(seed)
        self.noise_multiplier=float(self.rng.choice([1.,2.,5.])) if self.training else 1.
        obs,info=self.env.reset(seed=seed,options={'mode':'grid'})
        self.previous=score(info);self.high_water=self.previous;self.stall_seconds=0.
        self.frames=0;self.last_action=np.zeros(2,dtype=np.float32)
        info['track']=track
        return self.vision.update(obs,reset=True),info
    def step(self,action):
        action=np.clip(np.asarray(action,dtype=np.float32),-1,1)
        reward=0.;terminated=truncated=False
        for _ in range(self.repeat):
            # Independent extra noise, combined variance equals multiplier^2 * base variance.
            extra=np.sqrt(self.noise_multiplier**2-1)*np.array([.001,.01])
            noisy=np.clip(action+self.rng.normal(size=2)*extra,-1,1)
            obs,_,terminated,truncated,info=self.env.step(noisy);self.frames+=1
            current=score(info);delta=current-self.previous
            collision=bool(info.get('wall_collision',False))
            progress=delta if not collision and abs(delta)<.1 else 0.
            # Approximate signed metres avoids favouring short tracks per unit distance.
            reward+=progress*LENGTHS.get(self.track,100.)-.02*self.dt-2.*float(collision)
            if current>self.high_water+.0005:self.high_water=current;self.stall_seconds=0.
            else:self.stall_seconds+=self.dt
            self.previous=current
            if self.training and self.stall_seconds>=4.:
                terminated=True;reward-=1.;info['training_end']='stall'
            if terminated or truncated:break
        # Time limit is a truncation for replay bootstrapping, not failure.
        limit=25. if self.track=='circle' else 100.
        if terminated and not collision and float(info['time'])>limit:
            terminated=False;truncated=True
        info['track']=self.track;info['noise_multiplier']=self.noise_multiplier
        return self.vision.update(obs),float(reward),bool(terminated),bool(truncated),info
    def close(self):
        if self.env is not None:close_env(self.env);self.env=None

def random_shift(images,pad=4):
    """One integer translation per sample, shared across the four temporal frames."""
    n,c,h,w=images.shape
    padded=F.pad(images.float(),(pad,pad,pad,pad),mode='replicate')
    offsets=torch.randint(0,2*pad+1,(n,2),device=images.device)
    yy=torch.arange(h,device=images.device)[None,:,None]+offsets[:,0,None,None]
    xx=torch.arange(w,device=images.device)[None,None,:]+offsets[:,1,None,None]
    return padded.permute(0,2,3,1)[torch.arange(n,device=images.device)[:,None,None],yy,xx].permute(0,3,1,2).to(images.dtype)

class ShiftReplayBuffer(ReplayBuffer):
    def sample(self,batch_size,env=None):
        batch=super().sample(batch_size,env)
        return batch._replace(observations=random_shift(batch.observations),
                              next_observations=random_shift(batch.next_observations))

class UniversalAgent:
    """Same image-only SAC model for any remote map with official .02 s steps."""
    def __init__(self,path):
        self.model=SAC.load(path,device='cpu');self.vision=Vision();self.steps=0;self.action=None
        self.model.predict(np.zeros((4,84,84),dtype=np.uint8),deterministic=True)
    def act(self,obs):
        obs=np.asarray(obs,dtype=np.uint8)
        if obs.shape!=(3,128,128):raise ValueError(f'Unexpected image shape {obs.shape}')
        if self.steps%4==0:
            stacked=self.vision.update(obs,reset=self.steps==0)
            self.action=np.clip(self.model.predict(stacked,deterministic=True)[0],-1,1)
        self.steps+=1
        return self.action.copy()

def new_model(env,seed=91,buffer_size=20000):
    return SAC('CnnPolicy',env,learning_rate=1e-4,buffer_size=buffer_size,
        learning_starts=1024,batch_size=64,tau=.01,gamma=.99,
        train_freq=4,gradient_steps=1,ent_coef='auto_0.01',target_entropy=-2.,
        replay_buffer_class=ShiftReplayBuffer,seed=seed,device='cuda',verbose=1,
        policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256),
            net_arch=[128,128],activation_fn=torch.nn.Tanh,share_features_extractor=False))

def bootstrap(model,out,samples=2048,updates=800):
    """One-time distillation of BOTH existing experts into one actor; not runtime routing."""
    paths={t:ROOT/'demo_models/continuous_full_motor'/f'{t}.zip' for t in ('circle','austria')}
    teachers={t:PPO.load(p,device='cuda') for t,p in paths.items()}
    for extractor in (model.actor.features_extractor,model.critic.features_extractor,model.critic_target.features_extractor):
        extractor.load_state_dict(teachers['austria'].policy.features_extractor.state_dict())
    observations=[];actions=[]
    for track,teacher in teachers.items():
        env=MultiTrackRace((track,),training=True)
        try:
            obs,_=env.reset(seed=91)
            for i in range(samples//2):
                action,_=teacher.predict(obs,deterministic=True)
                observations.append(obs.copy());actions.append(action.copy())
                nxt,r,t,tr,info=env.step(action)
                # Expert experience seeds replay; after bootstrap all actions come from SAC.
                model.replay_buffer.add(obs[None],nxt[None],action[None],np.array([r]),np.array([t or tr]),[dict(info,**{'TimeLimit.truncated':tr and not t})])
                obs=nxt
                if t or tr:obs,_=env.reset()
                if i%256==0:atomic_json(out/'status.json',dict(state='collecting_initial_experts',track=track,samples=len(observations)))
        finally:env.close()
    x=torch.as_tensor(np.stack(observations),device=model.device)
    y=torch.as_tensor(np.stack(actions),device=model.device)
    optimizer=torch.optim.Adam(list(model.actor.features_extractor.parameters())+
        list(model.actor.latent_pi.parameters())+list(model.actor.mu.parameters()),lr=1e-4)
    model.actor.train()
    for i in range(updates):
        idx=torch.randint(len(x),(64,),device=model.device)
        pred=model.actor(random_shift(x[idx]),deterministic=True)
        loss=F.mse_loss(pred,y[idx]);optimizer.zero_grad();loss.backward();optimizer.step()
    with torch.no_grad():
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-2.)
    model.critic.features_extractor.load_state_dict(model.actor.features_extractor.state_dict())
    model.critic_target.load_state_dict(model.critic.state_dict())
    model.actor.optimizer.state.clear()
    atomic_json(out/'bootstrap.json',dict(samples=len(x),updates=updates,last_augmented_mse=float(loss),
        note='one-time actor initialization, not driving success; no imitation loss during SAC',
        sources={t:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for t,p in paths.items()}))
    del teachers,x,y;torch.cuda.empty_cache()

def evaluate(model_path,out,tracks=TRAIN_TRACKS,seeds=(7100,7101)):
    model=SAC.load(model_path,device='cpu');rows=[]
    for track in tracks:
        for seed in seeds:
            env=MultiTrackRace((track,),training=False)
            try:
                obs,info=env.reset(seed=seed);initial=score(info);hit=False
                while True:
                    action,_=model.predict(obs,deterministic=True)
                    obs,_,t,tr,info=env.step(action)
                    hit |= bool(info.get('wall_collision',False))
                    if t or tr:break
                rows.append(dict(track=track,seed=seed,score=score(info),net_progress=score(info)-initial,
                    collision=int(hit),env_time=float(info['time']),initial_score=initial))
                print(json.dumps(rows[-1]),flush=True)
            finally:env.close()
    summaries={t:dict(mean_score=float(np.mean([r['score'] for r in rows if r['track']==t])),
        net_progress=float(np.mean([r['net_progress'] for r in rows if r['track']==t])),
        collision_rate=float(np.mean([r['collision'] for r in rows if r['track']==t]))) for t in tracks}
    # Equal map weighting; no held-out map participates in checkpoint selection.
    qualities=[v['net_progress']-.5*v['collision_rate'] for v in summaries.values()]
    metric=float(.75*np.mean(qualities)+.25*min(qualities))
    atomic_json(Path(out),dict(episodes=rows,tracks=summaries,selection_metric=metric,
        protocol='fixed starts; standard noise; collision-stop on every map for conservative comparison'))
    return metric

class Validation(BaseCallback):
    def __init__(self,out,hours,every=25000,best=-float('inf')):
        super().__init__();self.out=out;self.deadline=time.time()+hours*3600;self.every=every;self.next_eval=every;self.best=best
    def status(self,state,**extra):
        atomic_json(self.out/'status.json',dict(state=state,decision_steps=self.num_timesteps,
            deadline_unix=self.deadline,best_metric=self.best if np.isfinite(self.best) else None,**extra))
    def _on_step(self):
        if time.time()>=self.deadline:return False
        if self.n_calls%1024==0:self.status('training')
        if self.num_timesteps<self.next_eval:return True
        self.next_eval+=self.every;path=self.out/f'checkpoint_{self.num_timesteps}.zip'
        self.model.save(path);self.status('evaluating')
        try:
            with path.with_suffix('.log').open('w') as log:
                subprocess.run([sys.executable,str(ROOT/'multitrack_sac.py'),'evaluate','--model',str(path),'--out',str(path.with_suffix('.json'))],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,self.deadline-time.time()))
        except subprocess.TimeoutExpired:return False
        result=json.loads(path.with_suffix('.json').read_text());value=result['selection_metric']
        for track,data in result['tracks'].items():
            for key,val in data.items():self.logger.record(f'eval/{track}/{key}',val)
        self.logger.record('eval/multitrack_selection',value);self.logger.dump(self.num_timesteps)
        if value>self.best+.005:
            self.best=value;self.model.save(self.out/'best_model.zip');atomic_json(self.out/'best_metrics.json',result)
        # Resume latest optimizer and replay; bounded disk use (one overwritten replay file).
        self.model.save(self.out/'latest_model.zip');self.model.save_replay_buffer(self.out/'replay_buffer.pkl')
        self.status('training');return True

def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);seed_all(args.seed)
    env=Monitor(MultiTrackRace(training=True,seed=args.seed),str(out/'monitor.csv'))
    model=None
    try:
        model=new_model(env,args.seed)
        atomic_json(out/'config.json',dict(method='SAC + random-shift replay augmentation (DrQ-inspired, not exact DrQ)',
            train_tracks=TRAIN_TRACKS,heldout_tracks=HELDOUT_TRACKS,seed=args.seed,hours=args.hours,
            fixed_start=True,noise_multipliers=[1,2,5],render_mode='rgb_array_birds_eye',policy_input='4x84x84 grayscale only',
            actions='continuous [-1,1]^2; no track identifier',buffer_size=20000,learning_rate=1e-4,
            replay_bytes_approx=20000*4*84*84*2,initialization='one-time two-expert distillation, then SAC only'))
        bootstrap(model,out)
        model.learning_starts=0  # Replay already contains the expert bootstrap transitions.
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        # Only release physics here; Monitor must keep its CSV writer open for learn().
        env.env.close()
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        with (out/'baseline.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'multitrack_sac.py'),'evaluate','--model',str(out/'starting_model.zip'),
                '--out',str(out/'baseline.json')],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
        baseline=json.loads((out/'baseline.json').read_text());atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Validation(out,args.hours,best=baseline['selection_metric'])
        model.learn(total_timesteps=100000000,callback=callback)
        model.save(out/'final_model.zip');model.save_replay_buffer(out/'replay_buffer.pkl');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)));raise
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate','launch','audit','client'])
    p.add_argument('--out');p.add_argument('--model');p.add_argument('--hours',type=float,default=24);p.add_argument('--seed',type=int,default=91)
    p.add_argument('--heldout',action='store_true')
    destination=p.add_mutually_exclusive_group();destination.add_argument('--code');destination.add_argument('--url')
    args=p.parse_args();torch.set_num_threads(2)
    if args.command=='client':
        from client_demo_official import connect
        agent=UniversalAgent(Path(args.model).resolve())
        connect(agent,args.url or args.code or input('Demo code: ').strip());return
    prepare_scenarios()
    if args.command=='train':train(args)
    elif args.command=='evaluate':evaluate(Path(args.model).resolve(),Path(args.out).resolve(),HELDOUT_TRACKS if args.heldout else TRAIN_TRACKS)
    elif args.command=='audit':
        rows=[]
        for track in WORLDS:
            env=MultiTrackRace((track,),training=False)
            try:
                obs,info=env.reset(seed=123);before=info['time']
                for _ in range(3):obs,r,t,tr,info=env.step([.15,0])
                assert obs.shape==(4,84,84)
                rows.append(dict(track=track,shape=list(obs.shape),dt=env.dt,repeat=env.repeat,time=float(info['time']),progress=float(info['progress'])))
                print(json.dumps(rows[-1]),flush=True)
            finally:env.close()
        atomic_json(ROOT/'multitrack_scenarios/audit.json',rows)
    else:
        out=ROOT/'runs'/('multitrack_sac_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
        import shutil
        for filename in ('multitrack_sac.py','test_multitrack_sac.py'):
            shutil.copyfile(ROOT/filename,out/filename)
        with (out/'train.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'multitrack_sac.py'),'train','--out',str(out),'--hours',str(args.hours),'--seed',str(args.seed)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,hours=args.hours));print(out,flush=True)

if __name__=='__main__':main()

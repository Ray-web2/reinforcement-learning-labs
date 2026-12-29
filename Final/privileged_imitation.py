"""Privileged PPO teacher -> image-only BC/DAgger student, gated by driving evaluation."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from multitrack_sac_v2 import ROOT,ProgressRace,TRAIN_TRACKS,HELDOUT_TRACKS,LENGTHS,prepare_scenarios,atomic_json,score,seed_all
from vision_student import StudentNet

def centerline(world):
    maps=world._maps;occ=maps['occupancy'];rr,cc=np.where(occ.map>.5)
    progress=maps['progress'].map[rr,cc];clearance=maps['obstacle'].map[rr,cc]
    bins=np.minimum((progress*1000).astype(int),999)
    order=np.lexsort((-clearance,bins));unique,first=np.unique(bins[order],return_index=True)
    chosen=order[first];xy=np.array([occ.to_meter(int(r),int(c)) for r,c in zip(rr[chosen],cc[chosen])])
    query=np.arange(1000)
    xp=np.concatenate([unique[-1:]-1000,unique,unique[:1]+1000])
    return np.stack([np.interp(query,xp,np.concatenate([xy[-1:,i],xy[:,i],xy[:1,i]])) for i in range(2)],axis=1)

class TeacherEnv(ProgressRace):
    observation_space=gym.spaces.Box(-10.,10.,(40,),np.float32)
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.routes={};self.image=None;self.previous_control=np.zeros(2)
    def features(self,info):
        world=self.env.env.unwrapped._scenario.world
        if self.track not in self.routes:self.routes[self.track]=centerline(world)
        pose=np.asarray(info['pose']);vel=np.asarray(info['velocity']);yaw=pose[5]
        c,s=np.cos(yaw),np.sin(yaw)
        ahead=np.array([.5,1.,2.,3.,5.])/LENGTHS.get(self.track,100.)
        indices=((float(info['progress'])+ahead)%1.*1000).astype(int)
        relative=self.routes[self.track][indices]-pose[:2]
        waypoints=np.stack([relative[:,0]*c+relative[:,1]*s,-relative[:,0]*s+relative[:,1]*c],axis=1).ravel()/5.
        # Virtual forward range scan computed from the full drivable-area map.
        angles=yaw+np.linspace(-np.pi/2,np.pi/2,24);distances=np.linspace(.1,6.,60)
        x=pose[0]+np.cos(angles[:,None])*distances;y=pose[1]+np.sin(angles[:,None])*distances
        grid=world._maps['occupancy'];rows=(grid._height-(y-grid._origin[1])/grid.resolution).astype(int)
        cols=((x-grid._origin[0])/grid.resolution).astype(int)
        valid=(rows>=0)&(rows<grid._height)&(cols>=0)&(cols<grid._width)
        free=valid&(grid.map[np.clip(rows,0,grid._height-1),np.clip(cols,0,grid._width-1)]>.5)
        first=np.argmax(~free,axis=1);rays=np.where(free.all(1),6.,distances[first])/6.
        motion=np.array([vel[0]*c+vel[1]*s,-vel[0]*s+vel[1]*c,vel[5]])/5.
        result=np.concatenate([waypoints,rays,motion,[float(info['obstacle'])],self.previous_control])
        return np.clip(result,-10,10).astype(np.float32)
    def reset(self,**kwargs):
        self.previous_control=np.zeros(2);self.image,info=super().reset(**kwargs)
        return self.features(info),info
    def step(self,action):
        self.image,r,t,tr,info=super().step(action);self.previous_control=np.asarray(action).copy()
        return self.features(info),r,t,tr,info

def factory(track,seed,out):
    def build():
        torch.set_num_threads(1)
        return Monitor(TeacherEnv((track,),training=True,seed=seed),str(out/f'{track}_monitor.csv'))
    return build

def evaluate_teacher(model_path,out):
    model=PPO.load(model_path,device='cpu');rows=[]
    for track in TRAIN_TRACKS:
        for seed,noise in ((9100,1.),(9101,3.)):
            env=TeacherEnv((track,),training=False,seed=seed)
            try:
                obs,info=env.reset(seed=seed);env.noise_multiplier=noise;initial=score(info);lap=int(info['lap'])
                hit=False
                while True:
                    a,_=model.predict(obs,deterministic=True);obs,_,t,tr,info=env.step(a)
                    hit|=bool(info.get('wall_collision',False))
                    if t or tr:break
                rows.append(dict(track=track,seed=seed,noise=noise,score=score(info),net_progress=score(info)-initial,
                    completed_lap=int(info['lap'])>lap,collision=hit))
                print(json.dumps(rows[-1]),flush=True)
            finally:env.close()
    # Train student only from a teacher completing a clean lap on every tested map/seed.
    ready=all(r['completed_lap'] and not r['collision'] for r in rows)
    metric=float(np.mean([r['net_progress'] for r in rows]))
    result=dict(rows=rows,ready=ready,metric=metric);atomic_json(Path(out),result);return result

class TeacherValidation(BaseCallback):
    def __init__(self,out,deadline):
        super().__init__();self.out=out;self.deadline=deadline;self.next_eval=25000;self.best=-1e9;self.ready=False
    def _on_step(self):
        if self.n_calls%256==0:
            atomic_json(self.out/'status.json',dict(state='teacher_training',steps=self.num_timesteps,deadline_unix=self.deadline))
        if time.time()>=self.deadline:return False
        if self.num_timesteps<self.next_eval:return True
        self.next_eval+=25000;path=self.out/f'teacher_{self.num_timesteps}.zip';self.model.save(path)
        atomic_json(self.out/'status.json',dict(state='teacher_evaluation',steps=self.num_timesteps,deadline_unix=self.deadline))
        try:
            with path.with_suffix('.log').open('w') as log:
                subprocess.run([sys.executable,'-u',str(ROOT/'privileged_imitation.py'),'evaluate','--model',str(path),
                    '--out',str(path.with_suffix('.json'))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                    timeout=max(1,self.deadline-time.time()))
        except subprocess.TimeoutExpired:return False
        result=json.loads(path.with_suffix('.json').read_text())
        if result['metric']>self.best or result['ready']:
            self.best=result['metric'];self.model.save(self.out/'teacher_best.zip');atomic_json(self.out/'teacher_best_metrics.json',result)
        self.ready=result['ready'];self.logger.record('eval/teacher_progress',result['metric'])
        return not self.ready

class ImageDataset:
    def __init__(self,capacity=30000):
        self.images=np.empty((capacity,4,84,84),np.uint8);self.actions=np.empty((capacity,2),np.float32)
        self.tracks=np.empty(capacity,np.int8);self.capacity=capacity;self.count=0;self.pos=0
    def add(self,image,action,track):
        self.images[self.pos]=image;self.actions[self.pos]=action;self.tracks[self.pos]=track
        self.pos=(self.pos+1)%self.capacity;self.count=min(self.count+1,self.capacity)
    def batch(self,size):
        available=np.unique(self.tracks[:self.count]);chosen=np.random.choice(available,size)
        indices=np.array([np.random.choice(np.flatnonzero(self.tracks[:self.count]==t)) for t in chosen])
        return torch.as_tensor(self.images[indices],device='cuda'),torch.as_tensor(self.actions[indices],device='cuda')

def collect(teacher,student,data,steps,beta,deadline,seed):
    env=TeacherEnv(training=True,seed=seed)
    try:
        obs,_=env.reset(seed=seed)
        for _ in range(steps):
            if time.time()>=deadline:break
            label=np.clip(teacher.predict(obs,deterministic=True)[0],-1,1)
            image=env.image.copy();data.add(image,label,TRAIN_TRACKS.index(env.track))
            if np.random.random()<beta:action=label
            else:
                with torch.no_grad():action=student(torch.as_tensor(image[None],device='cuda')).cpu().numpy()[0]
            obs,_,t,tr,_=env.step(action)
            if t or tr:obs,_=env.reset()
    finally:env.close()

def evaluate_student(student,deadline):
    rows=[]
    for track in TRAIN_TRACKS:
        for seed,noise in ((9200,1.),(9201,3.)):
            if time.time()>=deadline:return None
            env=ProgressRace((track,),training=False,seed=seed)
            try:
                obs,info=env.reset(seed=seed);env.noise_multiplier=noise;initial=score(info);hit=False
                while True:
                    with torch.no_grad():a=student(torch.as_tensor(obs[None],device='cuda')).cpu().numpy()[0]
                    obs,_,t,tr,info=env.step(a);hit|=bool(info.get('wall_collision',False))
                    if t or tr:break
                    if time.time()>=deadline:return None
                rows.append(dict(track=track,seed=seed,score=score(info),net_progress=score(info)-initial,collision=hit))
            finally:env.close()
    return dict(rows=rows,metric=float(np.mean([r['net_progress'] for r in rows])))

def student_stage(out,deadline):
    teacher=PPO.load(out/'teacher_best.zip',device='cpu');student=StudentNet().cuda();optimizer=torch.optim.Adam(student.parameters(),lr=1e-4)
    data=ImageDataset();best=-1e9;iteration=0
    while time.time()<deadline:
        beta=1. if iteration==0 else max(0.,.8-.2*(iteration-1))
        atomic_json(out/'status.json',dict(state='student_collection',iteration=iteration,beta=beta,deadline_unix=deadline))
        collect(teacher,student,data,10000 if iteration==0 else 2500,beta,deadline,5000+iteration)
        if data.count<128:break
        losses=[]
        for _ in range(1000):
            if time.time()>=deadline:break
            x,y=data.batch(128);pred=student(x);loss=torch.nn.functional.smooth_l1_loss(pred,y)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1.);optimizer.step()
            losses.append(float(loss.detach()))
        torch.save(student.state_dict(),out/'student_latest.pt')
        result=evaluate_student(student,deadline)
        if result is not None:
            result.update(iteration=iteration,beta=beta,samples=data.count,mean_loss=float(np.mean(losses)) if losses else None)
            atomic_json(out/f'student_eval_{iteration}.json',result)
            if result['metric']>best:
                best=result['metric'];torch.save(student.state_dict(),out/'student_best.pt');atomic_json(out/'student_best_metrics.json',result)
        iteration+=1
    np.savez_compressed(out/'student_dataset.npz',images=data.images[:data.count],actions=data.actions[:data.count],tracks=data.tracks[:data.count])

def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);seed_all(args.seed)
    deadline=time.time()+args.hours*3600
    atomic_json(out/'config.json',dict(hours=args.hours,seed=args.seed,train_tracks=TRAIN_TRACKS,
        reserved_tracks=HELDOUT_TRACKS,fixed_starts=True,render_mode='rgb_array_birds_eye',
        teacher='PPO MLP [128,128], 40 privileged features: local waypoints/ranges/body velocity/clearance/last action',
        student='CNN, 4x84x84 images only, BC then DAgger; no map/state input',
        gate='all 10 teacher validation episodes clean and complete >=1 lap',
        teacher_lr=3e-4,n_steps=256,n_envs=5,batch_size=256,n_epochs=5,gamma=.995,gae_lambda=.95,
        budget='teacher then student share a single wall-clock deadline; student skipped if teacher gate never passes'))
    env=None
    try:
        atomic_json(out/'status.json',dict(state='teacher_initializing',deadline_unix=deadline))
        env=SubprocVecEnv([factory(t,args.seed+i,out) for i,t in enumerate(TRAIN_TRACKS)],start_method='spawn')
        model=PPO('MlpPolicy',env,learning_rate=3e-4,n_steps=256,batch_size=256,n_epochs=5,
            gamma=.995,gae_lambda=.95,clip_range=.15,target_kl=.02,ent_coef=.005,
            policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128])),seed=args.seed,device='cpu',verbose=1)
        model.set_logger(configure(str(out/'teacher_logs'),['stdout','csv','tensorboard']))
        callback=TeacherValidation(out,deadline);model.learn(100000000,callback=callback)
        model.save(out/'teacher_final.zip');env.close();env=None
        if callback.ready and time.time()<deadline:student_stage(out,deadline)
        atomic_json(out/'status.json',dict(state='completed',teacher_ready=callback.ready,
            student_available=(out/'student_best.pt').exists(),deadline_unix=deadline))
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)));raise
    finally:
        if env is not None:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','launch','evaluate'])
    p.add_argument('--out');p.add_argument('--model');p.add_argument('--hours',type=float,default=24);p.add_argument('--seed',type=int,default=495)
    args=p.parse_args();torch.set_num_threads(2);prepare_scenarios()
    if args.command=='evaluate':evaluate_teacher(Path(args.model),Path(args.out))
    elif args.command=='train':train(args)
    else:
        out=ROOT/'runs'/('privileged_imitation_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
        for name in ('privileged_imitation.py','vision_student.py','multitrack_sac.py','multitrack_sac_v2.py'):
            shutil.copyfile(ROOT/name,out/name)
        with (out/'train.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'privileged_imitation.py'),'train','--out',str(out),
                '--hours',str(args.hours),'--seed',str(args.seed)],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid));print(out,flush=True)

if __name__=='__main__':main()

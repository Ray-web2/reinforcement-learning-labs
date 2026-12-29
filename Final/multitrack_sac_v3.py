"""Continue the best shared policy with persistent, track-weighted regularization.

Fixed starts; track labels only enter training losses, never policy inference.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from multitrack_sac_v2 import (ROOT,TRAIN_TRACKS,StableSAC,BalancedReplay,ProgressRace,
    prepare_scenarios,atomic_json,eval_process,seed_all)

SOURCE=ROOT/'runs/multitrack_sac_v2_20261217_145807/checkpoint_75000.zip'

class RetainedReplay(BalancedReplay):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.retained={i:[] for i in range(len(TRAIN_TRACKS))}
        self.seen=np.zeros(len(TRAIN_TRACKS),dtype=np.int64)
    def add(self,*args,**kwargs):
        infos=kwargs.get('infos',args[5] if len(args)>5 else None)
        obs=kwargs.get('obs',args[0] if args else None);track=int(infos[0]['track_id'])
        # Keep every fourth early observation, up to 128 per map, independent of ring eviction.
        if self.seen[track]%4==0 and len(self.retained[track])<128:
            self.retained[track].append(np.asarray(obs[0],dtype=np.uint8).copy())
        self.seen[track]+=1
        super().add(*args,**kwargs)
    def anchor_batch(self,count=32):
        available=[t for t,images in self.retained.items() if images]
        tracks=np.random.choice(available,count)
        images=np.stack([self.retained[t][np.random.randint(len(self.retained[t]))] for t in tracks])
        return torch.as_tensor(images,device=self.device),tracks

class PersistentSAC(StableSAC):
    actor_rate=1e-6
    def _weighted_anchor(self,obs,reference,tracks):
        error=(self.actor(obs,deterministic=True)-reference).square().mean(dim=1)
        # Protect learned competition maps; allow more adaptation on the three new maps.
        weights=torch.as_tensor(np.where(np.asarray(tracks)<2,1000.,25.),device=self.device,dtype=error.dtype)
        return (weights*error).mean(),error.mean(),weights.mean()
    def _actor_regularization(self,batch,reference,weight):
        current=self._weighted_anchor(batch.observations,reference,self.replay_buffer.last_sample_tracks)
        obs,tracks=self.replay_buffer.anchor_batch()
        with torch.no_grad():target=self.reference_actor(obs,deterministic=True)
        retained=self._weighted_anchor(obs,target,tracks)
        return .5*(current[0]+retained[0]),.5*(current[1]+retained[1]),float(.5*(current[2]+retained[2]))

def resume_model(env,seed=293,buffer_size=30000,warmup=5000):
    model=PersistentSAC.load(SOURCE,env=env,device='cuda',replay_buffer_class=RetainedReplay,
                             buffer_size=buffer_size,seed=seed)
    # Resume the selected actor/critics/optimizers, not the poor latest checkpoint.
    # No matching 75k replay snapshot exists, so use fresh replay and a critic-only refill.
    model.reference_actor.load_state_dict(model.actor.state_dict())
    model.critic_warmup_steps=model.num_timesteps+warmup
    model.learning_starts=0
    return model

class Validation(BaseCallback):
    def __init__(self,out,hours,baseline,start):
        super().__init__();self.out=out;self.deadline=time.time()+hours*3600
        self.best=baseline['selection_metric'];self.start=start;self.next_eval=start+25000
        self.floors={t:baseline['tracks'][t]['net_progress'] for t in ('circle','austria')}
        self.bad_checks=0;self.rollbacks=0
    def status(self,state):
        atomic_json(self.out/'status.json',dict(state=state,total_steps=self.num_timesteps,
            added_steps=self.num_timesteps-self.start,updates=self.model._n_updates,
            best_metric=self.best,deadline_unix=self.deadline,rollbacks=self.rollbacks))
    def _on_step(self):
        if self.n_calls%1024==0:self.status('training')
        if time.time()>=self.deadline:return False
        if self.num_timesteps<self.next_eval:return True
        self.next_eval+=25000;path=self.out/f'checkpoint_{self.num_timesteps}.zip'
        self.model.save(path);self.status('evaluating')
        try:result=eval_process(path,path.with_suffix('.json'),max(1,self.deadline-time.time()))
        except subprocess.TimeoutExpired:return False
        for track,data in result['tracks'].items():
            for key,value in data.items():self.logger.record(f'eval/{track}/{key}',value)
        self.logger.record('eval/selection',result['selection_metric']);self.logger.dump(self.num_timesteps)
        protected=all(result['tracks'][t]['net_progress']>=.9*v for t,v in self.floors.items())
        if protected and result['selection_metric']>self.best+.005:
            self.best=result['selection_metric'];self.model.save(self.out/'best_model.zip')
            atomic_json(self.out/'best_metrics.json',result)
        deteriorated=any(result['tracks'][t]['net_progress']<.7*v for t,v in self.floors.items())
        self.bad_checks=self.bad_checks+1 if deteriorated else 0
        if self.bad_checks>=2:
            saved=PersistentSAC.load(self.out/'best_model.zip',device='cpu')
            self.model.actor.load_state_dict(saved.actor.state_dict())
            self.model.reference_actor.load_state_dict(saved.actor.state_dict())
            self.model.actor.optimizer.state.clear()
            self.model.actor_rate=max(1e-7,self.model.actor_rate*.5)
            self.rollbacks+=1;self.bad_checks=0
            atomic_json(self.out/f'rollback_{self.num_timesteps}.json',dict(
                reason='two consecutive evaluations below 70% of initial Circle/Austria progress',
                actor_lr=self.model.actor_rate,restored='best_model.zip actor',
                critic='kept; fresh actor optimizer state',metrics=result['tracks']))
        self.model.save(self.out/'latest_model.zip');self.model.save_replay_buffer(self.out/'replay_buffer.pkl')
        self.status('training');return True

def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);seed_all(args.seed)
    env=Monitor(ProgressRace(training=True,seed=args.seed),str(out/'monitor.csv'),info_keywords=('track','noise_multiplier'))
    model=None
    try:
        model=resume_model(env,args.seed)
        atomic_json(out/'config.json',dict(method='SAC persistent track-weighted reference penalty',hours=args.hours,
            seed=args.seed,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            start_steps=model.num_timesteps,critic_refill_steps=5000,anchor_weights=dict(circle=1000,austria=1000,other=25),
            retained_observations_per_track=128,regularizer='50% current augmented replay + 50% retained raw images',
            actor_lr=model.actor_rate,critic_lr=1e-4,fixed_starts=True,train_tracks=TRAIN_TRACKS,
            replay='fresh; source checkpoint has no matching replay snapshot',no_anchor_decay=True))
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=eval_process(out/'starting_model.zip',out/'baseline.json');atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Validation(out,args.hours,baseline,model.num_timesteps)
        model.learn(100000000,callback=callback,reset_num_timesteps=False)
        model.save(out/'final_model.zip');model.save_replay_buffer(out/'replay_buffer.pkl')
        # One final held-out evaluation, never used for training or checkpoint selection.
        callback.status('heldout_evaluation')
        try:
            with (out/'heldout.log').open('w') as log:
                subprocess.run([sys.executable,'-u',str(ROOT/'multitrack_sac_v2.py'),'evaluate',
                    '--model',str(out/'best_model.zip'),'--out',str(out/'heldout.json'),'--heldout'],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=900,check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            atomic_json(out/'heldout_error.json',dict(error=repr(exc)))
        callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)));raise
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','launch'])
    p.add_argument('--out');p.add_argument('--hours',type=float,default=24);p.add_argument('--seed',type=int,default=293)
    args=p.parse_args();torch.set_num_threads(2);prepare_scenarios()
    if args.command=='train':train(args)
    else:
        out=ROOT/'runs'/('multitrack_sac_v3_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
        for name in ('multitrack_sac.py','multitrack_sac_v2.py','multitrack_sac_v3.py','test_multitrack_sac_v3.py'):
            shutil.copyfile(ROOT/name,out/name)
        with (out/'train.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'multitrack_sac_v3.py'),'train','--out',str(out),
                '--hours',str(args.hours),'--seed',str(args.seed)],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,hours=args.hours));print(out,flush=True)

if __name__=='__main__':main()

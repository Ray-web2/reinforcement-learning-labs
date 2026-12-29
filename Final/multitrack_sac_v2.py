"""SAC revision: progress-first selection, balanced replay, critic warmup.

Single image-only policy; fixed starts. Original experiment remains reproducible.
"""
import argparse
import copy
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
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import polyak_update
from multitrack_sac import (ROOT, MultiTrackRace, TRAIN_TRACKS, HELDOUT_TRACKS,
    LENGTHS, random_shift, prepare_scenarios, score, seed_all, atomic_json)

SOURCE=ROOT/'runs/multitrack_sac_20261215_232345/starting_model.zip'

class ProgressRace(MultiTrackRace):
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        self.noise_multiplier=float(self.rng.choice([1.,2.,3.])) if self.training else 1.
        self.idle_seconds=0.
        return obs,info

    def step(self,action):
        action=np.clip(np.asarray(action,dtype=np.float32),-1,1)
        reward=0.;terminated=truncated=False
        for _ in range(self.repeat):
            extra=np.sqrt(self.noise_multiplier**2-1)*np.array([.001,.01])
            noisy=np.clip(action+self.rng.normal(size=2)*extra,-1,1)
            obs,_,terminated,truncated,info=self.env.step(noisy)
            current=score(info);delta=current-self.previous
            collision=bool(info.get('wall_collision',False))
            valid=not collision and abs(delta)<.1
            # Only pay for previously unreached progress; oscillation earns no extra reward.
            advance=min(max(0.,current-self.high_water),max(0.,delta)) if valid else 0.
            reward+=advance*LENGTHS.get(self.track,100.)-.1*self.dt-2.*float(collision)
            if current>self.high_water:self.high_water=current
            # Low forward speed (<.1 m/s), including braking/reversing, accumulates idle time.
            moving=valid and delta*LENGTHS.get(self.track,100.)/self.dt>.1
            self.idle_seconds=0. if moving else self.idle_seconds+self.dt
            self.previous=current
            if self.training and self.idle_seconds>=2.:
                terminated=True;reward-=5.;info['training_end']='stall'
            if terminated or truncated:break
        limit=25. if self.track=='circle' else 100.
        if terminated and not collision and info.get('training_end')!='stall' and float(info['time'])>limit:
            terminated=False;truncated=True
        info.update(track=self.track,track_id=TRAIN_TRACKS.index(self.track) if self.track in TRAIN_TRACKS else -1,
                    noise_multiplier=self.noise_multiplier,idle_seconds=self.idle_seconds)
        return self.vision.update(obs),float(reward),bool(terminated),bool(truncated),info

class BalancedReplay(ReplayBuffer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.track_ids=np.full(self.buffer_size,-1,dtype=np.int8)
    def add(self,*args,**kwargs):
        infos=kwargs.get('infos',args[5] if len(args)>5 else None)
        self.track_ids[self.pos]=infos[0]['track_id']
        super().add(*args,**kwargs)
    def sample(self,batch_size,env=None):
        upper=self.buffer_size if self.full else self.pos
        ids=self.track_ids[:upper];present=np.unique(ids[ids>=0])
        # Uniform over available tracks, then uniform over their stored transitions.
        chosen=np.random.choice(present,batch_size)
        indices=np.empty(batch_size,dtype=np.int64)
        for track in present:
            mask=chosen==track
            indices[mask]=np.random.choice(np.flatnonzero(ids==track),int(mask.sum()))
        self.last_sample_tracks=ids[indices].copy()
        batch=self._get_samples(indices,env)
        return batch._replace(observations=random_shift(batch.observations,pad=2),
                              next_observations=random_shift(batch.next_observations,pad=2))

class StableSAC(SAC):
    # SAC calls this at every training update. Freeze actor only while Q learns.
    critic_warmup_steps=15000
    actor_rate=3e-6
    def _setup_model(self):
        super()._setup_model()
        self.reference_actor=copy.deepcopy(self.actor)
        for p in self.reference_actor.parameters():p.requires_grad_(False)
        for p in self.actor.features_extractor.parameters():p.requires_grad_(False)
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['reference_actor']
    def _get_torch_save_params(self):
        state,variables=super()._get_torch_save_params()
        return state+['reference_actor'],variables
    def _update_learning_rate(self,optimizers):
        super()._update_learning_rate(optimizers)
        rate=0. if self.num_timesteps<self.critic_warmup_steps else self.actor_rate
        for group in self.actor.optimizer.param_groups:group['lr']=rate
        self.logger.record('train/actor_learning_rate',rate)

    def train(self,gradient_steps,batch_size=64):
        # SB3 2.3.2 SAC update with fixed alpha and a temporary reference-action penalty.
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer,self.critic.optimizer])
        actor_losses=[];critic_losses=[];anchors=[]
        weight=100.*max(0.,1.-self.num_timesteps/200000.)
        for step in range(gradient_steps):
            batch=self.replay_buffer.sample(batch_size,env=self._vec_normalize_env)
            actions,log_prob=self.actor.action_log_prob(batch.observations)
            with torch.no_grad():
                next_actions,next_log=self.actor.action_log_prob(batch.next_observations)
                target=torch.cat(self.critic_target(batch.next_observations,next_actions),dim=1).min(1,keepdim=True).values
                target=batch.rewards+(1-batch.dones)*self.gamma*(target-self.ent_coef_tensor*next_log.reshape(-1,1))
                reference=self.reference_actor(batch.observations,deterministic=True)
            critic_loss=.5*sum(F.mse_loss(q,target) for q in self.critic(batch.observations,batch.actions))
            self.critic.optimizer.zero_grad();critic_loss.backward();self.critic.optimizer.step()
            q=torch.cat(self.critic(batch.observations,actions),dim=1).min(1,keepdim=True).values
            penalty,anchor,logged_weight=self._actor_regularization(batch,reference,weight)
            actor_loss=(self.ent_coef_tensor*log_prob.reshape(-1,1)-q).mean()+penalty
            self.actor.optimizer.zero_grad();actor_loss.backward();self.actor.optimizer.step()
            if step%self.target_update_interval==0:
                polyak_update(self.critic.parameters(),self.critic_target.parameters(),self.tau)
                polyak_update(self.batch_norm_stats,self.batch_norm_stats_target,1.)
            actor_losses.append(actor_loss.item());critic_losses.append(critic_loss.item());anchors.append(anchor.item())
        self._n_updates+=gradient_steps
        for key,value in dict(n_updates=self._n_updates,actor_loss=np.mean(actor_losses),critic_loss=np.mean(critic_losses),
                              anchor_mse=np.mean(anchors),anchor_weight=logged_weight,ent_coef=float(self.ent_coef_tensor)).items():
            self.logger.record('train/'+key,value)

    def _actor_regularization(self,batch,reference,weight):
        anchor=F.mse_loss(self.actor(batch.observations,deterministic=True),reference)
        return weight*anchor,anchor,weight

def make_model(env,seed=192,buffer_size=30000):
    model=StableSAC('CnnPolicy',env,learning_rate=1e-4,buffer_size=buffer_size,
        learning_starts=0,batch_size=64,tau=.005,gamma=.995,train_freq=4,gradient_steps=1,
        ent_coef=.001,replay_buffer_class=BalancedReplay,seed=seed,device='cuda',verbose=1,
        policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=256),net_arch=[128,128],
                           activation_fn=torch.nn.Tanh,share_features_extractor=False))
    source=SAC.load(SOURCE,device='cpu')
    model.actor.load_state_dict(source.actor.state_dict())
    # Preserve the pretrained visual representation while learning control/Q heads.
    # This deliberately limits representation adaptation; revisit only after validation.
    for parameter in model.actor.features_extractor.parameters():parameter.requires_grad_(False)
    # Q heads start fresh under the corrected reward; don't load stale values or replay.
    model.critic.features_extractor.load_state_dict(model.actor.features_extractor.state_dict())
    model.critic_target.load_state_dict(model.critic.state_dict())
    with torch.no_grad():
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-3.)
    model.reference_actor.load_state_dict(model.actor.state_dict())
    return model

def selection(rows):
    # Equal map weighting. No reward for collision avoidance by stopping.
    per={t:dict(mean_score=float(np.mean([r['score'] for r in rows if r['track']==t])),
                net_progress=float(np.mean([r['net_progress'] for r in rows if r['track']==t])),
                lap_completion_rate=float(np.mean([r['completed_lap'] for r in rows if r['track']==t])),
                stall_rate=float(np.mean([r['stalled'] for r in rows if r['track']==t])),
                collision_rate=float(np.mean([r['collision'] for r in rows if r['track']==t])))
         for t in sorted(set(r['track'] for r in rows))}
    qualities=[v['net_progress']+.25*v['lap_completion_rate']-.25*v['stall_rate'] for v in per.values()]
    return float(np.mean(qualities)),per

def evaluate(path,out,heldout=False,seeds_noise=((8100,1.),(8101,3.))):
    model=StableSAC.load(path,device='cpu');rows=[]
    for track in HELDOUT_TRACKS if heldout else TRAIN_TRACKS:
        for seed,multiplier in seeds_noise:
            env=ProgressRace((track,),training=False)
            try:
                obs,info=env.reset(seed=seed);env.noise_multiplier=multiplier
                initial=score(info);initial_lap=int(info['lap']);hit=False;stalled=False
                while True:
                    action,_=model.predict(obs,deterministic=True)
                    obs,_,t,tr,info=env.step(action)
                    hit |= bool(info.get('wall_collision',False))
                    stalled |= env.idle_seconds>=2.
                    if t or tr:break
                row=dict(track=track,seed=seed,noise_multiplier=multiplier,score=score(info),
                    net_progress=score(info)-initial,completed_lap=int(info['lap'])>initial_lap,
                    collision=int(hit),stalled=int(stalled),env_time=float(info['time']))
                rows.append(row);print(json.dumps(row),flush=True)
            finally:env.close()
    metric,tracks=selection(rows)
    result=dict(episodes=rows,tracks=tracks,selection_metric=metric,
        protocol='fixed grid; 1x/3x noise; all maps collision-stop; no evaluation early stall termination')
    atomic_json(Path(out),result);return result

class Validation(BaseCallback):
    def __init__(self,out,hours,best):
        super().__init__();self.out=out;self.deadline=time.time()+hours*3600
        self.best=best;self.next_eval=25000
    def status(self,state):
        atomic_json(self.out/'status.json',dict(state=state,decision_steps=self.num_timesteps,
            updates=self.model._n_updates,best_metric=self.best,deadline_unix=self.deadline))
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
        if result['selection_metric']>self.best+.005:
            self.best=result['selection_metric'];self.model.save(self.out/'best_model.zip')
            atomic_json(self.out/'best_metrics.json',result)
        self.model.save(self.out/'latest_model.zip');self.model.save_replay_buffer(self.out/'replay_buffer.pkl')
        self.status('training');return True

def eval_process(model,out,timeout=900):
    with out.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'multitrack_sac_v2.py'),'evaluate','--model',str(model),'--out',str(out)],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)
    return json.loads(out.read_text())

def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);seed_all(args.seed)
    env=Monitor(ProgressRace(training=True,seed=args.seed),str(out/'monitor.csv'),info_keywords=('track','noise_multiplier'))
    model=None
    try:
        atomic_json(out/'config.json',dict(method='SAC v2 balanced replay + critic warmup',hours=args.hours,seed=args.seed,
            train_tracks=TRAIN_TRACKS,heldout_tracks=HELDOUT_TRACKS,fixed_start=True,noise=[1,2,3],
            reward='new high-water metres - .1/second - 2 collision - 5 at 2s stall',
            critic_lr=1e-4,actor_lr=3e-6,actor_encoder_frozen=True,critic_warmup_steps=15000,entropy=.001,gamma=.995,
            reference_action_penalty='100 * max(0,1-steps/200000) * mean squared action difference; training only',
            buffer_size=30000,augmentation_pad=2,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()))
        model=make_model(env,args.seed);model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=eval_process(out/'starting_model.zip',out/'baseline.json');atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Validation(out,args.hours,baseline['selection_metric'])
        model.learn(100000000,callback=callback)
        model.save(out/'final_model.zip');model.save_replay_buffer(out/'replay_buffer.pkl');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)));raise
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate','launch'])
    p.add_argument('--out');p.add_argument('--model');p.add_argument('--hours',type=float,default=24)
    p.add_argument('--seed',type=int,default=192);p.add_argument('--heldout',action='store_true')
    args=p.parse_args();torch.set_num_threads(2);prepare_scenarios()
    if args.command=='evaluate':evaluate(Path(args.model),Path(args.out),args.heldout)
    elif args.command=='train':train(args)
    else:
        out=ROOT/'runs'/('multitrack_sac_v2_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
        for name in ('multitrack_sac_v2.py','test_multitrack_sac_v2.py','multitrack_sac.py'):
            shutil.copyfile(ROOT/name,out/name)
        with (out/'train.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'multitrack_sac_v2.py'),'train','--out',str(out),
                '--hours',str(args.hours),'--seed',str(args.seed)],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,hours=args.hours));print(out,flush=True)

if __name__=='__main__':main()

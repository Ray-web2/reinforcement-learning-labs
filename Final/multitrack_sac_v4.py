"""Bound exploration distribution and restore coherent actor/critic/replay snapshots."""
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
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from multitrack_sac_v3 import (ROOT,TRAIN_TRACKS,PersistentSAC,RetainedReplay,ProgressRace,
    prepare_scenarios,atomic_json,seed_all,Validation as PriorValidation)
from multitrack_sac_v2 import evaluate

SOURCE=ROOT/'runs/multitrack_sac_v3_20261218_113338/best_model.zip'
SEEDS_NOISE=((8100,1.),(8101,3.),(8102,1.),(8103,3.))

class BoundedSAC(PersistentSAC):
    def train(self,gradient_steps,batch_size=64):
        # A callback can replace replay while collect_rollouts still holds the old
        # buffer reference. Wait for the next collection to refill the new buffer.
        if self.replay_buffer.size()<batch_size:
            self.logger.record('train/replay_refill_pending',self.replay_buffer.size())
            self.refill_skips=getattr(self,'refill_skips',0)+1
            return
        return super().train(gradient_steps,batch_size)
    def _setup_model(self):
        super()._setup_model()
        for p in self.actor.log_std.parameters():p.requires_grad_(False)
    def _actor_regularization(self,batch,reference,weight):
        with torch.no_grad():
            _,log_std,_=self.actor.get_action_dist_params(batch.observations)
            self.logger.record('train/latent_action_std',float(log_std.exp().mean()))
        return super()._actor_regularization(batch,reference,weight)

def resume_model(env,seed=394,buffer_size=30000,warmup=10000):
    model=BoundedSAC.load(SOURCE,env=env,device='cuda',replay_buffer_class=RetainedReplay,
                          buffer_size=buffer_size,seed=seed)
    with torch.no_grad():
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-3.)
    model.actor.optimizer.state.clear()
    model.reference_actor.load_state_dict(model.actor.state_dict())
    model.critic_warmup_steps=model.num_timesteps+warmup;model.learning_starts=0
    model.actor_rate=min(model.actor_rate,1e-6)  # Preserve any reduction in the selected checkpoint.
    return model

def eval_process(path,out,timeout=1800,heldout=False):
    command=[sys.executable,'-u',str(ROOT/'multitrack_sac_v4.py'),'evaluate','--model',str(path),'--out',str(out)]
    if heldout:command.append('--heldout')
    with out.with_suffix('.log').open('w') as log:
        subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    return json.loads(out.read_text())

def baseline_result(model,out):
    # Reuse this task's completed baseline only if every inference tensor and
    # all evaluated track/seed/noise combinations are identical.
    cached=ROOT/'runs/multitrack_sac_v4_pilot'
    if (cached/'baseline.json').exists() and (cached/'starting_model.zip').exists():
        old=BoundedSAC.load(cached/'starting_model.zip',device='cpu')
        same=all(torch.equal(v.detach().cpu(),old.actor.state_dict()[k]) for k,v in model.actor.state_dict().items())
        result=json.loads((cached/'baseline.json').read_text())
        expected={(t,s,n) for t in TRAIN_TRACKS for s,n in SEEDS_NOISE}
        observed={(r['track'],r['seed'],r['noise_multiplier']) for r in result['episodes']}
        if same and observed==expected and len(result['episodes'])==len(expected):
            result['reused_from']=str(cached/'baseline.json')
            result['reuse_check']='all actor state tensors and evaluation combinations identical'
            atomic_json(out/'baseline.json',result);return result
    return eval_process(out/'starting_model.zip',out/'baseline.json')

def restore_complete(model,out):
    """Restore coupled learning state. Keep monotonic runtime step/update counters."""
    previous_rate=model.actor_rate
    saved=BoundedSAC.load(out/'best_model.zip',device='cpu')
    model.policy.load_state_dict(saved.policy.state_dict())
    model.reference_actor.load_state_dict(saved.actor.state_dict())
    model.actor.optimizer.load_state_dict(saved.actor.optimizer.state_dict())
    model.critic.optimizer.load_state_dict(saved.critic.optimizer.state_dict())
    model.load_replay_buffer(out/'best_replay.pkl')
    model.actor_rate=max(1e-7,previous_rate*.5)
    model.critic_warmup_steps=model.num_timesteps+5000

class Validation(PriorValidation):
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
            self.model.save_replay_buffer(self.out/'best_replay.pkl')
            atomic_json(self.out/'best_metrics.json',result)
        deteriorated=any(result['tracks'][t]['net_progress']<.7*v for t,v in self.floors.items())
        self.bad_checks=self.bad_checks+1 if deteriorated else 0
        if self.bad_checks>=2:
            restore_complete(self.model,self.out)
            self.rollbacks+=1;self.bad_checks=0
            atomic_json(self.out/f'rollback_{self.num_timesteps}.json',dict(
                restored='actor, critics, target critics, optimizers, matching replay; reference refreshed',
                actor_lr=self.model.actor_rate,critic_warmup_until=self.model.critic_warmup_steps,
                reason='two evaluations below 70% of baseline protected-map progress'))
        self.model.save(self.out/'latest_model.zip');self.model.save_replay_buffer(self.out/'replay_buffer.pkl')
        self.status('training');return True

def train(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);seed_all(args.seed)
    env=Monitor(ProgressRace(training=True,seed=args.seed),str(out/'monitor.csv'),info_keywords=('track','noise_multiplier'))
    model=None
    try:
        if args.resume_run:
            previous=Path(args.resume_run).resolve()
            model=BoundedSAC.load(previous/'interrupted_model.zip',env=env,device='cuda')
            model.load_replay_buffer(previous/'replay_buffer.pkl')
            model.critic_warmup_steps=model.num_timesteps+5000
        else:model=resume_model(env,args.seed)
        atomic_json(out/'config.json',dict(method='SAC v4 fixed latent exploration + complete rollback',
            seed=args.seed,hours=args.hours,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            resumed_run=args.resume_run,replay_minimum_for_update=model.batch_size,
            fixed_latent_std=float(np.exp(-3)),actor_lr=model.actor_rate,warmup_steps=10000,
            fixed_starts=True,validation=list(SEEDS_NOISE),anchor_weights=[1000,1000,25,25,25],
            initial_replay='fresh; previous best has no matching replay',
            rollback='coupled policy/critic/optimizers and matching best replay + 5000 critic-only refill'))
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        model.save_replay_buffer(out/'best_replay.pkl')
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=baseline_result(model,out);atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Validation(out,args.hours,baseline,model.num_timesteps)
        model.learn(100000000,callback=callback,reset_num_timesteps=False)
        model.save(out/'final_model.zip');model.save_replay_buffer(out/'replay_buffer.pkl')
        callback.status('heldout_evaluation')
        try:eval_process(out/'best_model.zip',out/'heldout.json',heldout=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            atomic_json(out/'heldout_error.json',dict(error=repr(exc)))
        callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='failed',error=repr(exc)));raise
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','launch','evaluate'])
    p.add_argument('--out');p.add_argument('--model');p.add_argument('--heldout',action='store_true')
    p.add_argument('--resume-run')
    p.add_argument('--hours',type=float,default=24);p.add_argument('--seed',type=int,default=394)
    args=p.parse_args();torch.set_num_threads(2);prepare_scenarios()
    if args.command=='evaluate':evaluate(Path(args.model),Path(args.out),args.heldout,SEEDS_NOISE)
    elif args.command=='train':train(args)
    else:
        out=ROOT/'runs'/('multitrack_sac_v4_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
        for name in ('multitrack_sac.py','multitrack_sac_v2.py','multitrack_sac_v3.py','multitrack_sac_v4.py','test_multitrack_sac_v4.py'):
            shutil.copyfile(ROOT/name,out/name)
        with (out/'train.log').open('w') as log:
            command=[sys.executable,'-u',str(ROOT/'multitrack_sac_v4.py'),'train','--out',str(out),
                '--hours',str(args.hours),'--seed',str(args.seed)]
            if args.resume_run:command+=['--resume-run',args.resume_run]
            proc=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,hours=args.hours));print(out,flush=True)

if __name__=='__main__':main()

"""Selection only on fixed starts with five reproducible action-noise seeds."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from racing import ROOT, make_env, close_env, seed_all, score
from racing_v2 import atomic_json
from racing_continuous_full_motor import PPO, ContinuousAgent
from stable_baselines3.common.callbacks import BaseCallback

def utility(result):
    grid=result['grid']
    return grid['mean_score']-.04*grid['collisions']

def evaluate(track,model_path,out):
    out=Path(out).resolve()
    model=PPO.load(model_path,device='cpu');rows=[]
    for seed in range(1000,1005):
        seed_all(seed)  # AFTER PPO.load; preserve existing grid validation protocol.
        env=make_env(track)
        try:
            obs,info=env.reset(seed=seed,options={'mode':'grid'})
            initial=score(info);agent=ContinuousAgent(model);hit=False;clean=0.
            while True:
                action,_=agent.predict(obs)
                obs,_,t,tr,info=env.step(action)
                hit |= bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
                if not hit:clean=max(clean,score(info)-initial)
                if t or tr:break
            rows.append(dict(seed=seed,mode='grid',initial_score=initial,score=score(info),
                net_progress=score(info)-initial,collision=int(hit),clean_full_lap=int(clean>=1),clean_two_laps=int(clean>=2)))
            print(json.dumps(rows[-1]),flush=True)
        finally:close_env(env)
    result={'grid':dict(mean_score=float(np.mean([r['score'] for r in rows])),
        net_progress=float(np.mean([r['net_progress'] for r in rows])),
        collisions=sum(r['collision'] for r in rows),stalls=sum(r['net_progress']<.1 for r in rows),
        clean_full_lap=sum(r['clean_full_lap'] for r in rows),clean_two_laps=sum(r['clean_two_laps'] for r in rows))}
    atomic_json(out,dict(summary=result,episodes=rows,protocol='fixed grid only; noise seeds 1000-1004; fresh world each episode; official termination'))

class Checkpoints(BaseCallback):
    def __init__(self,out,track,hours,baseline,offset=0):
        super().__init__();self.out=out;self.track=track;self.deadline=time.time()+hours*3600
        self.offset=offset;self.next_eval=offset+50000;self.best=utility(baseline)

    def status(self,state,**extra):
        atomic_json(self.out/'status.json',dict(state=state,decision_steps=self.num_timesteps,
            added_steps=self.num_timesteps-self.offset,deadline_unix=self.deadline,
            best_utility=self.best,selection='fixed_only_mean_score_minus_0.04_collision_episodes',**extra))

    def _on_step(self):
        if time.time()>=self.deadline:return False
        if self.n_calls%1024==0:self.status('training')
        if self.num_timesteps<self.next_eval:return True
        self.next_eval+=50000;path=self.out/f'checkpoint_{self.num_timesteps}.zip';self.model.save(path)
        self.status('evaluating')
        try:
            with path.with_suffix('.log').open('w') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),self.track,str(path),str(path.with_suffix('.json'))],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(.1,self.deadline-time.time()))
        except subprocess.TimeoutExpired:return False
        result=json.loads(path.with_suffix('.json').read_text())['summary'];value=utility(result)
        for key,val in result['grid'].items():self.logger.record(f'eval/grid_{key}',val)
        self.logger.record('eval/fixed_selection_utility',value);self.logger.dump(self.num_timesteps)
        if value>self.best+.005:
            self.best=value;self.model.save(self.out/'best_model.zip');atomic_json(self.out/'best_metrics.json',result)
        self.status('training',validation=result)
        return True

if __name__=='__main__':
    torch.set_num_threads(2);evaluate(sys.argv[1],sys.argv[2],Path(sys.argv[3]))

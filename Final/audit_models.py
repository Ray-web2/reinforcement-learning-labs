"""Frozen-model held-out evaluation and diagnostic stress tests."""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
from racing_v2 import PPO,ServerAgent,torch
from racing import ROOT,make_env,close_env,seed_all,score

def run(track):
    out=ROOT/'audit_20261120'
    model=PPO.load(str(out/'models'/f'{track}.zip'),device='cpu')
    torch.set_num_threads(2)
    env=make_env(track)
    rows=[]
    try:
        for condition,seeds in [('baseline',range(2000,2020)),('extra_noise',range(3000,3005)),('random_start',range(4000,4005))]:
            for seed in seeds:
                seed_all(seed);noise=np.random.default_rng(seed+90000)
                obs,info=env.reset(seed=seed,options={'mode':'random' if condition=='random_start' else 'grid'})
                agent=ServerAgent(model);initial=score(info);initial_lap=int(info['lap'])
                steps=0;collision=False;first_collision=None;first_lap=None;clean_lap=False
                before_collision=initial;inference=0.;wallstart=time.perf_counter()
                with gzip.open(out/f'{track}_{condition}_{seed}_trajectory.csv.gz','wt',newline='') as f:
                    writer=csv.writer(f);writer.writerow(['step','time','x','y','yaw','score','speed','motor','steering','collision','recovery_count'])
                    while True:
                        start=time.perf_counter();action,_=agent.predict(obs);inference+=time.perf_counter()-start
                        if condition=='extra_noise':action=np.clip(action+noise.normal(0,[.02,.05]),-1,1)
                        obs,_,terminated,truncated,info=env.step(action);steps+=1
                        hit=bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
                        if hit and not collision:first_collision=float(info['time'])
                        collision|=hit
                        if not collision:before_collision=max(before_collision,score(info))
                        if int(info['lap'])>initial_lap and first_lap is None:
                            first_lap=float(info['time']);clean_lap=not collision
                        if steps%5==0 or hit or terminated or truncated:
                            writer.writerow([steps,info['time'],info['pose'][0],info['pose'][1],info['pose'][5],score(info),np.linalg.norm(info['velocity'][:3]),*action,int(hit),len(info.get('collision_penalties',[]))])
                        if terminated or truncated:break
                row=dict(track=track,condition=condition,seed=seed,score=score(info),start_score=initial,net_progress=score(info)-initial,
                    env_time=float(info['time']),steps=steps,collision_ever=int(collision),first_collision_time=first_collision,
                    first_lap_time=first_lap,clean_first_lap=int(clean_lap),max_score_before_collision=before_collision,
                    recoveries=len(info.get('collision_penalties',[])),inference_seconds=inference,wall_seconds=time.perf_counter()-wallstart)
                rows.append(row)
                with (out/f'{track}_results.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=row);writer.writeheader();writer.writerows(rows)
                print(json.dumps(row),flush=True)
    finally:close_env(env)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['circle','austria']);run(p.parse_args().track)

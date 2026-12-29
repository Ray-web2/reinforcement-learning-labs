"""Historical v1 baseline, same corrected environment and held-out seeds.
Training budgets and environment versions differ: descriptive, not an ablation.
"""
import csv
from racing import ROOT,PPO,make_env,seed_all,close_env,score,torch
torch.set_num_threads(1)
out=ROOT/'audit_20261120'
for track in ['circle','austria']:
    model=PPO.load(str(ROOT/f'runs/long_20261118_104631/{track}/best_model.zip'),device='cpu')
    env=make_env(track);rows=[]
    try:
        for seed in range(2000,2020):
            seed_all(seed);obs,info=env.reset(seed=seed);lap=int(info['lap']);collision=False;cleanlap=False
            while True:
                action,_=model.predict(obs,deterministic=True)
                obs,_,t,tr,info=env.step(action)
                collision|=bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
                if int(info['lap'])>lap and not collision:cleanlap=True
                if t or tr:break
            row=dict(track=track,seed=seed,score=score(info),collision_ever=int(collision),clean_first_lap=int(cleanlap),env_time=float(info['time']))
            rows.append(row)
            with (out/f'{track}_historical_v1.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
            print(row,flush=True)
    finally:close_env(env)

"""Reproduce stalled policies using fixed starts and save action/progress traces."""
import json
import numpy as np
import torch
from stable_baselines3 import SAC
from multitrack_sac import ROOT, MultiTrackRace, prepare_scenarios, score, atomic_json

torch.set_num_threads(2)
prepare_scenarios()
run=ROOT/'runs/multitrack_sac_20261215_232345'
out=ROOT/'runs/multitrack_diagnosis_20261217'
out.mkdir(exist_ok=True)
model=SAC.load(run/'best_model.zip',device='cpu')
rows=[]
for track in ('austria','barcelona','berlin','torino'):
    env=MultiTrackRace((track,),training=False)
    trace=[]
    try:
        obs,info=env.reset(seed=7100);initial=score(info);high=initial;last=0.
        while True:
            a,_=model.predict(obs,deterministic=True)
            obs,r,t,tr,info=env.step(a)
            if score(info)>high+.0005:high=score(info);last=float(info['time'])
            trace.append(dict(time=float(info['time']),score=score(info),motor=float(a[0]),steering=float(a[1]),reward=r))
            if t or tr:break
        tail=trace[-min(125,len(trace)):]
        row=dict(track=track,net_progress=score(info)-initial,last_new_progress_time=last,
            seconds_since_progress=float(info['time'])-last,
            tail_motor_mean=float(np.mean([v['motor'] for v in tail])),
            tail_steering_mean=float(np.mean([v['steering'] for v in tail])),
            total_shaped_reward=float(sum(v['reward'] for v in trace)))
        rows.append(row);atomic_json(out/f'{track}_trace.json',trace);print(json.dumps(row),flush=True)
    finally:env.close()
atomic_json(out/'summary.json',rows)

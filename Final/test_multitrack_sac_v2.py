"""Regression tests plus short real-environment SAC pilot."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from multitrack_sac_v2 import (ProgressRace, BalancedReplay, StableSAC, make_model,
    selection, prepare_scenarios, ROOT, atomic_json)

torch.set_num_threads(2);prepare_scenarios()
def row(progress,stall,collision):
    return dict(track='austria',score=progress,net_progress=progress,
                completed_lap=False,stalled=stall,collision=collision)
assert selection([row(.4,0,1)])[0]>selection([row(.02,1,0)])[0]
env=ProgressRace(('circle',),training=True)
try:
    obs,_=env.reset(seed=123);reward=0.
    for i in range(200):
        obs,r,t,tr,info=env.step([-1.,0.]);reward+=r
        if t or tr:break
    assert t and info.get('training_end')=='stall' and r < -4., (info,r,reward)
    buffer=BalancedReplay(100,env.observation_space,env.action_space,device='cpu')
    for i in range(100):
        buffer.add(obs[None],obs[None],np.zeros((1,2)),np.zeros(1),np.zeros(1),[dict(track_id=0 if i<90 else 1)])
    buffer.sample(1000)
    fraction=float(np.mean(buffer.last_sample_tracks==1))
    assert .4<fraction<.6, fraction
finally:env.close()

out=ROOT/'runs/multitrack_sac_v2_pilot_anchor';out.mkdir(exist_ok=True)
env=Monitor(ProgressRace(training=True,seed=192),str(out/'monitor.csv'),info_keywords=('track','noise_multiplier'))
try:
    model=make_model(env,buffer_size=4096);model.critic_warmup_steps=1025
    actor=[p.detach().clone() for p in model.actor.parameters()]
    model.learn(1024)
    assert all(torch.equal(a,b) for a,b in zip(actor,model.actor.parameters())), 'actor changed during Q warmup'
    model.learn(1024,reset_num_timesteps=False)
    assert any(not torch.equal(a,b) for a,b in zip(actor,model.actor.parameters())), 'actor did not learn'
    assert model._n_updates>0
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    assert len(set(model.replay_buffer.track_ids[:model.replay_buffer.pos]))>=3
    model.save(out/'pilot_model.zip')
    restored=StableSAC.load(out/'pilot_model.zip',device='cpu')
    obs,_=env.reset(seed=193)
    action,_=restored.predict(obs,deterministic=True)
    assert np.isfinite(action).all() and (np.abs(action)<=1).all()
    result=dict(passed=True,steps=model.num_timesteps,updates=model._n_updates,
        replay_minority_sample_fraction=fraction,checks=['stall terminal penalty','progress-first selection',
        'balanced replay','frozen actor during critic warmup','actor and critic updates after warmup','finite save/load actions'])
    atomic_json(out/'result.json',result);print(result,flush=True)
finally:env.close()

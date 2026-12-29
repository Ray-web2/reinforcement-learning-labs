import json
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from multitrack_sac_v3 import ROOT,ProgressRace,PersistentSAC,resume_model,prepare_scenarios,atomic_json

torch.set_num_threads(2);prepare_scenarios()
out=ROOT/'runs/multitrack_sac_v3_pilot_strong';out.mkdir(exist_ok=True)
env=Monitor(ProgressRace(training=True,seed=293),str(out/'monitor.csv'))
try:
    model=resume_model(env,buffer_size=1024,warmup=513)
    original=[p.detach().clone() for p in model.actor.parameters()]
    model.learn(512,reset_num_timesteps=False)
    assert all(torch.equal(a,b) for a,b in zip(original,model.actor.parameters()))
    model.learn(1536,reset_num_timesteps=False)
    assert any(not torch.equal(a,b) for a,b in zip(original,model.actor.parameters()))
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    images,tracks=model.replay_buffer.anchor_batch(64)
    assert len(set(tracks))>=3
    with torch.no_grad():ref=model.reference_actor(images,deterministic=True)
    model.num_timesteps=1000000 # Verify regularization remains positive beyond the old cutoff.
    _,_,weight=model._weighted_anchor(images,ref,tracks)
    assert float(weight)>=10
    model.num_timesteps=77048
    model.save(out/'pilot_model.zip')
    model.save_replay_buffer(out/'replay_buffer.pkl')
    restored=PersistentSAC.load(out/'pilot_model.zip',device='cpu')
    restored.load_replay_buffer(out/'replay_buffer.pkl')
    assert sum(map(len,restored.replay_buffer.retained.values()))==sum(map(len,model.replay_buffer.retained.values()))
    obs,_=env.reset(seed=294)
    a,_=model.predict(obs,deterministic=True);b,_=restored.predict(obs,deterministic=True)
    np.testing.assert_allclose(a,b,atol=1e-3)
    atomic_json(out/'result.json',dict(passed=True,added_steps=2048,updates=model._n_updates,
        retained={str(k):len(v) for k,v in model.replay_buffer.retained.items()},weight_after_cutoff=float(weight)))
    print((out/'result.json').read_text(),flush=True)
finally:env.close()

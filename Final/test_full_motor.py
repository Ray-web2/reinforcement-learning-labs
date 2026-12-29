"""Verify full controls reach physics, policy conversion, and PPO save/load/update."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from test_continuous import Fake
from racing_continuous_full_motor import ContinuousRace,ContinuousAgent,decode,convert_policy,PPO
from racing import ROOT,make_env,close_env

torch.set_num_threads(2)
np.testing.assert_array_equal(decode([-2,2]),[-1,1])
fake=Fake();wrapped=ContinuousRace(fake);wrapped.reset()
wrapped.step([.95,-.7])
assert len(fake.actions)==4
np.testing.assert_allclose(fake.actions,np.tile([.95,-.7],(4,1)))
for track in ('circle','austria'):
    source=ROOT/'runs/continuous_resume48h_20261209_150149'/track/'best_model.zip'
    model=PPO.load(source,device='cpu')
    features=torch.randn(16,128)
    with torch.no_grad():
        before=model.policy.action_net(features).clone()
        std_before=model.policy.log_std.exp().clone()
    convert_policy(model)
    with torch.no_grad():
        after=model.policy.action_net(features)
        torch.testing.assert_close(after[:,0],.2+.4*before[:,0])
        torch.testing.assert_close(after[:,1],before[:,1])
        torch.testing.assert_close(model.policy.log_std.exp()[0],.4*std_before[0])
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'model.zip';model.save(path)
        loaded=PPO.load(path,device='cpu')
        assert loaded.motor_mapping=='full_identity_v1'
    env=ContinuousRace(make_env(track))
    try:
        smoke=PPO('CnnPolicy',env,n_steps=32,batch_size=16,n_epochs=1,device='cuda',verbose=0)
        smoke.learn(64)
        obs,_=env.reset();action,_=smoke.predict(obs)
        assert np.isfinite(decode(action)).all()
    finally:close_env(env)
print('PASS: full range, repeat, affine mean/std conversion, serialization, both-track PPO updates')

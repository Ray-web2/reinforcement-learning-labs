"""Real environment/SAC update checks and augmentation temporal consistency."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from multitrack_sac import prepare_scenarios,MultiTrackRace,new_model,random_shift,TRAIN_TRACKS

torch.set_num_threads(2);prepare_scenarios()
# Baseline evaluation releases physics, but must leave Monitor's episode log usable.
with tempfile.TemporaryDirectory() as tmp:
    monitored=Monitor(MultiTrackRace(training=True),str(Path(tmp)/'monitor.csv'))
    monitored.reset(seed=121)
    monitored.env.close()
    monitored.results_writer.write_row(dict(r=0.,l=0,t=0.))
    monitored.reset(seed=122)
    monitored.step(np.zeros(2,dtype=np.float32))
    monitored.close()
# Translation must preserve each frame's contents and relative temporal alignment.
base=torch.arange(84*84).reshape(1,1,84,84).float()
frames=torch.cat([base+i*10000 for i in range(4)],dim=1).repeat(3,1,1,1)
shifted=random_shift(frames)
assert shifted.shape==frames.shape
for c in range(1,4):torch.testing.assert_close(shifted[:,c]-shifted[:,0],torch.full((3,84,84),c*10000.))
env=MultiTrackRace(training=True)
try:
    tracks=[]
    for _ in TRAIN_TRACKS:
        obs,info=env.reset(seed=121);tracks.append(info['track'])
        assert obs.shape==(4,84,84) and env.env.render_mode=='rgb_array_birds_eye'
    assert tuple(tracks)==TRAIN_TRACKS
    model=new_model(env,buffer_size=256);model.learning_starts=16;model.batch_size=16
    model.learn(96)
    assert model._n_updates>0
    assert model.replay_buffer.size()>=96
    obs,_=env.reset(seed=122)
    before,_=model.predict(obs,deterministic=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'model.zip';model.save(p);restored=SAC.load(p,device='cuda')
        after,_=restored.predict(obs,deterministic=True)
        np.testing.assert_allclose(before,after,atol=1e-5)
        cpu=SAC.load(p,device='cpu');cpu_action,_=cpu.predict(obs,deterministic=True)
        np.testing.assert_allclose(before,cpu_action,atol=1e-3)
    assert before.shape==(2,) and np.isfinite(before).all() and (np.abs(before)<=1).all()
    print('PASS: five-track rotation; shared temporal augmentation; SAC gradients; save/load deterministic controls')
finally:env.close()

"""Verify pinned demo models match recordings and support the full-motor client."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from racing_continuous_full_motor import PPO, ContinuousAgent

torch.set_num_threads(1)
root=Path(__file__).resolve().parent/'demo_models/continuous_full_motor'
manifest=json.loads((root/'recording_manifest.json').read_text())
for track in ('circle','austria'):
    path=root/f'{track}.zip'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['models'][track]['sha256']
    model=PPO.load(path,device='cpu')
    assert model.motor_mapping=='full_identity_v1'
    action,_=ContinuousAgent(model).predict(np.zeros((3,128,128),dtype=np.uint8))
    assert action.shape==(2,) and np.isfinite(action).all() and (abs(action)<=1).all()
    print(track,'hash/load/predict OK')

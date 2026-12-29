import json
import numpy as np
import torch
from multitrack_sac_v3 import ROOT, PersistentSAC,RetainedReplay,TRAIN_TRACKS,atomic_json
torch.set_num_threads(2)
r=ROOT/'runs/multitrack_sac_v3_20261218_113338'
best=PersistentSAC.load(r/'best_model.zip',device='cpu')
late=PersistentSAC.load(r/'checkpoint_2000000.zip',device='cpu')
late.load_replay_buffer(r/'replay_buffer.pkl')
rows=[]
with torch.no_grad():
    for i,t in enumerate(TRAIN_TRACKS):
        x=torch.as_tensor(np.stack(late.replay_buffer.retained[i]),device='cpu')
        a=best.actor(x,deterministic=True);b=late.actor(x,deterministic=True)
        q_best=torch.cat(late.critic(x,a),dim=1).min(1).values
        q_late=torch.cat(late.critic(x,b),dim=1).min(1).values
        _,log_std,_=late.actor.get_action_dist_params(x)
        row=dict(track=t,samples=len(x),action_rmse=float((a-b).square().mean().sqrt()),
            action_max_difference=float((a-b).abs().max()),
            q_advantage_for_late_mean=float((q_late-q_best).mean()),
            fraction_q_prefers_late=float((q_late>q_best).float().mean()),
            latent_std_mean=log_std.exp().mean(0).tolist())
        rows.append(row);print(json.dumps(row),flush=True)
atomic_json(ROOT/'runs/sac_drift_diagnosis_20261219.json',rows)

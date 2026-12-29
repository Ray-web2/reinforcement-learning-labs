"""Replay three failed seeds and one successful control without changing actions."""
import csv,json,sys
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from racing_v2 import PPO,ServerAgent,torch,atomic_json
from racing import ROOT,make_env,close_env,seed_all,score

out=ROOT/('failure_analysis_fresh_'+sys.argv[1]);out.mkdir(exist_ok=True)
torch.set_num_threads(2)
model=PPO.load(ROOT/'heldout_20261127/models/austria_new.zip',device='cpu')
seed_all(6000);env=make_env('austria');summaries=[]
try:
    for seed in [int(sys.argv[1])]:
        seed_all(seed);obs,info=env.reset(seed=seed,options={'mode':'grid'})
        agent=ServerAgent(model);rows=[];images=deque(maxlen=30)
        while True:
            action,_=agent.predict(obs)
            row=dict(time=float(info['time']),lap=int(info['lap']),progress=float(info['progress']),
                x=float(info['pose'][0]),y=float(info['pose'][1]),yaw=float(info['pose'][5]),
                speed=float(np.linalg.norm(info['velocity'][:3])),
                yaw_rate=float(info['velocity'][5]),obstacle=float(info['obstacle']),
                motor=float(action[0]),steering=float(action[1]))
            rows.append(row)
            if len(rows)%5==0:images.append((row.copy(),obs.copy()))
            obs,_,t,tr,info=env.step(action)
            penalties=[float(v) for v in info.get('collision_penalties',[])]
            hit=bool(info.get('wall_collision',False)) or len(penalties)>0
            if t or tr:
                tail=rows[-100:]
                summary=dict(seed=seed,collision=hit,time=float(info['time']),
                    pre_collision_or_stop=rows[-1],penalties=penalties,
                    remaining_after_penalty=100-float(info['time'])-sum(penalties),
                    terminated=bool(t),truncated=bool(tr),
                    last2s_mean_speed=float(np.mean([r['speed'] for r in tail])),
                    last2s_brake_frames=sum(r['motor']<0 for r in tail),
                    last2s_strong_steer_frames=sum(abs(r['steering'])>=.65 for r in tail))
                summaries.append(summary);print(json.dumps(summary),flush=True)
                break
        with (out/f'seed_{seed}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        chosen=list(images)[::5][-6:]
        canvas=Image.new('RGB',(6*256,295),'#18202b');draw=ImageDraw.Draw(canvas)
        for i,(r,frame) in enumerate(chosen):
            canvas.paste(Image.fromarray(frame.transpose(1,2,0)).resize((256,256)),(i*256,0))
            draw.text((i*256+3,258),f"t={r['time']:.2f} p={r['progress']:.3f}",fill='white')
            draw.text((i*256+3,276),f"v={r['speed']:.2f} m={r['motor']:.2f} s={r['steering']:.2f}",fill='white')
        canvas.save(out/f'seed_{seed}_camera.png')
    atomic_json(out/'summary.json',summaries)
finally:close_env(env)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
z=np.load(ROOT/'vendor/final_project_env/models/scenes/austria_competition/maps/maps.npz')
mask=z['norm_distance_to_obstacle']>.25;r,c=np.where(mask)
fig,axes=plt.subplots(1,3,figsize=(15,5))
axes[0].scatter(c[::3]*.05-50,-50-(r[::3]-mask.shape[0])*.05,s=1,c='#dddddd')
for seed in [int(sys.argv[1])]:
    with (out/f'seed_{seed}.csv').open() as f:rows=list(csv.DictReader(f))
    get=lambda k:np.array([float(v[k]) for v in rows])
    axes[0].plot(get('x'),get('y'),label=str(seed),lw=1)
    if seed!=6000:axes[0].scatter(get('x')[-1],get('y')[-1],marker='x',s=70)
    idx=(get('lap')==1)&(get('progress')>=.42)&(get('progress')<=.62)
    axes[1].plot(get('progress')[idx],get('speed')[idx],label=str(seed),alpha=.8)
    axes[2].plot(get('progress')[idx],get('steering')[idx],label=str(seed),alpha=.6)
axes[0].set_aspect('equal');axes[0].set_title('First-lap trajectories (x = before collision)')
axes[1].set_title('Speed through the failure section');axes[1].set_ylabel('Linear speed (m/s)')
axes[2].set_title('Commanded steering through section')
for ax in axes:ax.legend();ax.grid(alpha=.2)
for ax in axes[1:]:ax.set_xlabel('Track progress')
fig.tight_layout();fig.savefig(out/'failure_comparison.png',dpi=150);plt.close(fig)



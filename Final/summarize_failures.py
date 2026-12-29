import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from racing import ROOT
from racing_v2 import atomic_json
out=ROOT/'failure_analysis_ordered_20261127'
def read(seed,folder=out):
    with (folder/f'seed_{seed}.csv').open() as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
success=[r for r in read(6000) if r['lap']==1]
comparison=[]
for seed in [6005,6013,6016]:
    rows=read(seed);last=rows[-1]
    control=min(success,key=lambda r:abs(r['progress']-last['progress']))
    fresh=json.loads((ROOT/f'failure_analysis_fresh_{seed}/summary.json').read_text())[0]
    fresh_start=read(seed,ROOT/f'failure_analysis_fresh_{seed}')[0]
    comparison.append(dict(seed=seed,pre_collision=last,matched_success=control,
        heading_difference_deg=float(np.degrees(np.arctan2(np.sin(last['yaw']-control['yaw']),np.cos(last['yaw']-control['yaw'])))),
        position_difference_m=float(np.hypot(last['x']-control['x'],last['y']-control['y'])),
        ordered_initial=rows[0],fresh_initial=fresh_start,
        fresh_result=dict(collision=fresh['collision'],time=fresh['time'],lap=fresh['pre_collision_or_stop']['lap'])))
atomic_json(out/'comparison.json',comparison)
z=np.load(ROOT/'vendor/final_project_env/models/scenes/austria_competition/maps/maps.npz')
mask=z['norm_distance_to_obstacle']>.25;r,c=np.where(mask)
fig,axes=plt.subplots(1,3,figsize=(15,5))
axes[0].scatter(c[::3]*.05-50,-50-(r[::3]-mask.shape[0])*.05,s=1,c='#dddddd')
for seed in [6000,6005,6013,6016]:
    rows=[r for r in read(seed) if r['lap']==1 and .42<=r['progress']<=.58]
    get=lambda k:np.array([r[k] for r in rows])
    label=f'{seed} '+('success' if seed==6000 else 'failure')
    line,=axes[0].plot(get('x'),get('y'),label=label,lw=1.5)
    if seed!=6000:axes[0].scatter(get('x')[-1],get('y')[-1],marker='x',s=70,color=line.get_color())
    axes[1].plot(get('progress'),get('speed'),label=label,alpha=.8)
    axes[2].plot(get('progress'),get('steering'),label=label,alpha=.6)
axes[0].set_aspect('equal');axes[0].set_xlim(-1,10);axes[0].set_ylim(-19,-10)
axes[0].set_title('Failure section (x = 0.02s before collision)')
axes[1].set_title('Speed');axes[1].set_ylabel('m/s')
axes[2].set_title('Commanded steering')
for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
for ax in axes[1:]:ax.set_xlabel('Track progress')
fig.tight_layout();fig.savefig(out/'focused_comparison.png',dpi=150);plt.close(fig)
print(json.dumps(comparison,indent=2))

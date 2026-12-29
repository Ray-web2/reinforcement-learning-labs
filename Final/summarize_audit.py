"""Produce held-out audit metrics and figures; no training or model selection."""
from pathlib import Path
import csv,json,math,gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
out=root/'audit_20261120'
summaries=[]
historical=[]
def wilson(k,n):
    z=1.96;p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]
for track in ['circle','austria']:
    rows=list(csv.DictReader((out/f'{track}_results.csv').open()))
    for condition in ['baseline','extra_noise','random_start']:
        group=[r for r in rows if r['condition']==condition]
        if not group:continue
        n=len(group);scores=[float(r['score']) for r in group];clean=sum(int(r['collision_ever'])==0 for r in group)
        laps=sum(int(r['clean_first_lap']) for r in group)
        summary=dict(track=track,condition=condition,n=n,mean_score=float(np.mean(scores)),std_score=float(np.std(scores,ddof=1)) if n>1 else None,
            mean_net_progress=float(np.mean([float(r['net_progress']) for r in group])),
            collision_free_episodes=clean,clean_first_lap=laps,clean_first_lap_wilson95=wilson(laps,n),
            mean_inference_seconds=float(np.mean([float(r['inference_seconds']) for r in group])))
        if track=='austria' and condition!='random_start':
            summary['conservative_first_turn_pass']=sum(float(r['max_score_before_collision'])>=.2 for r in group)
            summary['conservative_second_turn_pass']=sum(float(r['max_score_before_collision'])>=.42 for r in group)
        summaries.append(summary)
(out/'summary.json').write_text(json.dumps({'method':'Frozen models, unseen seeds. Wilson intervals do not account for broader environment shift.',
    'corner_gates':'Austria local conservative proxies at progress 0.20 and 0.42, visually mapped beyond TA turns. Not official TA thresholds.',
    'stress_noise':'Additional independent Gaussian motor std .02, steering std .05, then clipping. Existing TA noise remains.',
    'random_start':'TA random mode across track, stronger than small starting-position shifts; lap crossing is not full distance from arbitrary start.',
    'results':summaries},indent=2),encoding='utf-8')

for track in ['circle','austria']:
    file=out/f'{track}_historical_v1.csv'
    if file.exists():
        rows=list(csv.DictReader(file.open()))
        historical.append(dict(track=track,n=len(rows),mean_score=float(np.mean([float(r['score']) for r in rows])),
            clean_first_lap=sum(int(r['clean_first_lap']) for r in rows),collision_free_episodes=sum(int(r['collision_ever'])==0 for r in rows)))
(out/'historical_comparison.json').write_text(json.dumps({'caveat':'Same evaluation seeds/environment; unequal training budgets and training environments. Not an ablation or causal comparison.',
    'v1':historical,'v2':[r for r in summaries if r['condition']=='baseline']},indent=2),encoding='utf-8')

fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for ax,track in zip(axes,['circle','austria']):
    rows=list(csv.DictReader((out/f'{track}_results.csv').open()))
    for i,condition in enumerate(['baseline','extra_noise','random_start']):
        vals=[float(r['net_progress']) for r in rows if r['condition']==condition]
        if not vals:continue
        ax.scatter(np.full(len(vals),i)+np.linspace(-.12,.12,len(vals)),vals,alpha=.7)
        ax.plot([i-.23,i+.23],[np.mean(vals)]*2,color='black',lw=2)
    ax.set_xticks([0,1,2],['Unseen seeds','Extra noise','Random start']);ax.set_title(track.title());ax.grid(axis='y',alpha=.2)
    ax.set_ylabel('Net progress from episode start')
fig.suptitle('Frozen best models: held-out and stress tests (black line = mean)')
fig.tight_layout();fig.savefig(out/'heldout_results.png',dpi=160);plt.close(fig)

z=np.load(root/'vendor/final_project_env/models/scenes/austria_competition/maps/maps.npz')
mask=z['norm_distance_to_obstacle']>.25
r,c=np.where(mask);x=c*.05-50;y=-50-(r-mask.shape[0])*.05
fig,ax=plt.subplots(figsize=(8,8));ax.scatter(x[::3],y[::3],s=1,c='#dddddd',rasterized=True)
for path in sorted(out.glob('austria_baseline_*_trajectory.csv.gz')):
    with gzip.open(path,'rt') as f:rows=list(csv.DictReader(f))
    before=[];hit=None
    for row in rows:
        if int(row['collision']):hit=row;break
        before.append(row)
    ax.plot([float(v['x']) for v in before],[float(v['y']) for v in before],alpha=.3,color='#1478a8',lw=.8)
    if hit:
        # Recovery teleports in hit row: mark last pre-collision sample instead.
        if before:ax.scatter(float(before[-1]['x']),float(before[-1]['y']),c='#df503d',s=25)
for q,label in [(.20,'After turn 1'),(.42,'After turn 2')]:
    rr,cc=np.where(mask & (z['norm_distance_from_start']>=q)&(z['norm_distance_from_start']<q+.003))
    px=np.median(cc)*.05-50;py=-50-(np.median(rr)-mask.shape[0])*.05
    ax.scatter(px,py,c='green',s=70,marker='x');ax.annotate(label,(px,py),xytext=(-90,15),textcoords='offset points',color='green')
ax.set_aspect('equal');ax.set_title('Austria: trajectories before first collision\nRed = last sampled position before collision (up to 0.1s earlier)')
ax.set_xlabel('World x (m)');ax.set_ylabel('World y (m)');fig.tight_layout();fig.savefig(out/'austria_trajectories.png',dpi=160);plt.close(fig)
print(json.dumps(summaries,indent=2))

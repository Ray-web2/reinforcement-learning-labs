from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'report/assets'
ASSETS.mkdir(parents=True,exist_ok=True)
# Read saved checkpoints only. Training curves use decisions added within each run.
fig_,axes=plt.subplots(1,2,figsize=(10,3.5))
for ax,track in zip(axes,['circle','austria']):
    run=ROOT/'runs/observe24_20261123_172313'/track
    offset=4958192 if track=='circle' else 2707768
    data=[]
    for path in run.glob('checkpoint_*.json'):
        j=json.loads(path.read_text());step=int(path.stem.split('_')[1])
        data.append((step,j['summary']['grid']['mean_score'],j['summary']['random']['net_progress']))
    data.sort()
    ax.plot([(x[0]-offset)/1e6 for x in data],[x[1] for x in data],label='Grid score',lw=1)
    ax.plot([(x[0]-offset)/1e6 for x in data],[x[2] for x in data],label='Random net progress',lw=1,alpha=.65)
    ax.set_title(track.title());ax.set_xlabel('Added decision steps (million)');ax.grid(alpha=.2);ax.legend(fontsize=8)
axes[0].set_ylabel('Validation mean (5 episodes per condition)')
fig_.tight_layout();fig_.savefig(ASSETS/'learning_curves.png',dpi=180);plt.close(fig_)



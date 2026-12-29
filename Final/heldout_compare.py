"""Frozen old/new policies, paired unused seeds, unmodified official evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from racing_v2 import PPO, ServerAgent, torch, atomic_json
from racing import ROOT, VENDOR, make_env, close_env, seed_all, score


def evaluate(out, track, version, seeds=None, model_dir=None):
    seeds = list(range(6000,6020)) if seeds is None else list(seeds)
    model = PPO.load((model_dir or out/'models')/f'{track}_{version}.zip', device='cpu')
    seed_all(seeds[0])
    env = make_env(track)
    rows = []
    try:
        for seed in seeds:
            seed_all(seed)
            obs, info = env.reset(seed=seed, options={'mode': 'grid'})
            initial = score(info)
            agent = ServerAgent(model)
            collision = False
            clean_progress = 0.
            first_full_lap_time = None
            stationary = frames = 0
            while True:
                action, _ = agent.predict(obs)
                obs, _, terminated, truncated, info = env.step(action)
                frames += 1
                stationary += np.linalg.norm(info['velocity'][:3]) < .05
                collision |= bool(info.get('wall_collision', False)) or len(info.get('collision_penalties', [])) > 0
                net = score(info)-initial
                if not collision:
                    clean_progress = max(clean_progress, net)
                    if net >= 1 and first_full_lap_time is None:
                        first_full_lap_time = float(info['time'])
                if terminated or truncated:
                    break
            rows.append(dict(track=track, version=version, seed=seed, score=score(info),
                net_progress=net, collision=int(collision), clean_full_lap=int(clean_progress>=1),
                clean_two_laps=int(clean_progress>=2), max_clean_progress=clean_progress,
                first_full_lap_time=first_full_lap_time, stationary_fraction=stationary/frames,
                low_progress=int(net<.1), recoveries=len(info.get('collision_penalties', [])),
                env_time=float(info['time']), frames=frames))
            with (out/f'{track}_{version}.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader(); writer.writerows(rows)
            atomic_json(out/f'{track}_{version}_status.json', dict(state='evaluating', episodes=len(rows)))
            print(json.dumps(rows[-1]), flush=True)
        atomic_json(out/f'{track}_{version}_status.json', dict(state='completed', episodes=len(rows)))
    except BaseException as exc:
        atomic_json(out/f'{track}_{version}_status.json', dict(state='failed', episodes=len(rows), error=repr(exc)))
        raise
    finally:
        close_env(env)


def launch(out):
    (out/'models').mkdir(parents=True, exist_ok=False)
    manifest = dict(seeds=list(range(6000,6020)), start='grid', device='cpu',
        note='Preselected frozen policies; clean full lap requires >=1 net progress before any collision. No tuning on this test.',
        world_sha256=hashlib.sha256((VENDOR/'racecar_gym/bullet/world.py').read_bytes()).hexdigest(), models={})
    for track in ('circle','austria'):
        for version in ('old','new'):
            source = (ROOT/'audit_20261120/models'/f'{track}.zip' if version=='old' else
                      ROOT/'runs/observe24_20261124_190216'/track/'best_model.zip')
            target = out/'models'/f'{track}_{version}.zip'
            shutil.copyfile(source, target)
            manifest['models'][f'{track}_{version}'] = dict(source=str(source), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    atomic_json(out/'manifest.json', manifest)
    jobs=[]
    for track in ('circle','austria'):
        for version in ('old','new'):
            with (out/f'{track}_{version}.log').open('w') as log:
                proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'evaluate',
                    '--out',str(out),'--track',track,'--version',version],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append(dict(track=track,version=version,pid=proc.pid))
    atomic_json(out/'jobs.json',jobs)
    print(json.dumps(jobs))


def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    expected_seeds=json.loads((out/'manifest.json').read_text())['seeds']
    results=[]; pairs={}
    for track in ('circle','austria'):
        pairs[track]={}
        for version in ('old','new'):
            with (out/f'{track}_{version}.csv').open() as f: rows=list(csv.DictReader(f))
            assert len(rows)==20 and [int(r['seed']) for r in rows]==expected_seeds
            scores=np.array([float(r['score']) for r in rows]);pairs[track][version]=scores
            results.append(dict(track=track,version=version,n=len(rows),mean_score=float(scores.mean()),
                std_score=float(scores.std(ddof=1)), min_score=float(scores.min()),
                collisions=sum(int(r['collision']) for r in rows),
                clean_full_lap=sum(int(r['clean_full_lap']) for r in rows),
                clean_two_laps=sum(int(r['clean_two_laps']) for r in rows),
                low_progress=sum(int(r['low_progress']) for r in rows),
                mean_stationary_fraction=float(np.mean([float(r['stationary_fraction']) for r in rows]))))
    paired=[]
    for track, groups in pairs.items():
        d=groups['new']-groups['old']; rng=np.random.default_rng(12345)
        means=d[rng.integers(0,20,(10000,20))].mean(axis=1)
        paired.append(dict(track=track,mean_score_delta=float(d.mean()),
            bootstrap95=np.quantile(means,[.025,.975]).tolist(),new_higher=int((d>0).sum())))
    atomic_json(out/'summary.json',dict(results=results,paired=paired,
        limitation='20 paired evaluation seeds; one trained policy per version. Not evidence across independent training runs.'))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(track,groups) in zip(axes,pairs.items()):
        for old,new in zip(groups['old'],groups['new']): ax.plot([0,1],[old,new],color='gray',alpha=.35)
        for i,version in enumerate(('old','new')): ax.scatter(np.full(20,i),groups[version],label=version)
        ax.set_xticks([0,1],['Original demo','New candidate']); ax.set_title(track.title()); ax.set_ylabel('Official score')
    fig.suptitle(f'Paired held-out evaluation: seeds {expected_seeds[0]}–{expected_seeds[-1]}');fig.tight_layout();fig.savefig(out/'paired_scores.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(results=results,paired=paired),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['launch','evaluate','summarize'])
    p.add_argument('--out',required=True);p.add_argument('--track');p.add_argument('--version')
    args=p.parse_args();torch.set_num_threads(2);out=Path(args.out).resolve()
    if args.command=='launch':launch(out)
    elif args.command=='evaluate':evaluate(out,args.track,args.version)
    else:summarize(out)

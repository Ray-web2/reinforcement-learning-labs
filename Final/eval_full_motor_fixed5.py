"""Frozen-model held-out fixed-start evaluation, fresh process per episode."""
import argparse
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent

def episode(args):
    import torch
    from racing import make_env,close_env,seed_all,score
    from racing_continuous_full_motor import PPO,ContinuousAgent
    torch.set_num_threads(1)
    model=PPO.load(args.model,device='cpu')
    assert getattr(model,'motor_mapping',None)=='full_identity_v1'
    env=make_env(args.track)
    try:
        # PPO.load restores its saved seed: seed only AFTER loading the policy.
        seed_all(args.seed)
        obs,info=env.reset(seed=args.seed,options={'mode':'grid'})
        initial=score(info);agent=ContinuousAgent(model);hit=False;clean=0.;steps=0
        while True:
            action,_=agent.predict(obs)
            obs,_,terminated,truncated,info=env.step(action);steps+=1
            hit |= bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
            if not hit:clean=max(clean,score(info)-initial)
            if terminated or truncated:break
        row=dict(track=args.track,seed=args.seed,initial_score=initial,score=score(info),
            net_progress=score(info)-initial,collision=bool(hit),
            recovery_count=len(info.get('collision_penalties',[])),
            clean_full_lap=clean>=1,clean_two_laps=clean>=2,env_time=float(info['time']),steps=steps)
        Path(args.out).write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
    finally:close_env(env)

def run(args):
    out=ROOT/'runs'/('full_motor_fixed5_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir();source=Path(args.source).resolve();manifest={}
    seeds=[913001,913127,913309,913577,913891]
    for track in ('circle','austria'):
        path=source/track/'best_model.zip'
        if not path.exists():path=source/f'{track}_model.zip'
        for attempt in range(10):
            data=path.read_bytes()
            if data!=path.read_bytes():continue
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if z.testzip() is not None:continue
            except zipfile.BadZipFile:continue
            break
        else:raise RuntimeError('Unable to snapshot stable model')
        (out/f'{track}_model.zip').write_bytes(data)
        manifest[track]=dict(source=str(path),sha256=hashlib.sha256(data).hexdigest())
    (out/'manifest.json').write_text(json.dumps(dict(models=manifest,seeds=seeds,
        protocol='five preselected new seeds; fixed grid starts; original environment noise; fresh process per episode; official environment termination; no server HTTP model timer'),indent=2))
    print(str(out),flush=True);rows=[]
    for track in ('circle','austria'):
        for seed in seeds:
            target=out/f'{track}_{seed}.json'
            with (out/f'{track}_{seed}.log').open('w') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'episode','--track',track,
                    '--seed',str(seed),'--model',str(out/f'{track}_model.zip'),'--out',str(target)],
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600,cwd=ROOT)
            row=json.loads(target.read_text());rows.append(row);print(json.dumps(row),flush=True)
            (out/'episodes.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for track in ('circle','austria'):
        group=[r for r in rows if r['track']==track]
        summary[track]=dict(mean_score=sum(r['score'] for r in group)/5,
            mean_net_progress=sum(r['net_progress'] for r in group)/5,
            collision_episodes=sum(r['collision'] for r in group),
            clean_full_laps=sum(r['clean_full_lap'] for r in group),
            clean_two_laps=sum(r['clean_two_laps'] for r in group))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','episode'])
    p.add_argument('--source');p.add_argument('--model');p.add_argument('--out');p.add_argument('--track');p.add_argument('--seed',type=int)
    args=p.parse_args();run(args) if args.command=='run' else episode(args)


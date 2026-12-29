"""Continue frozen continuous best models, retaining PPO optimizer and step count."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
from racing_continuous_full_motor import ContinuousRace,PPO,Monitor,configure,torch
from fixed_start_selection import Checkpoints
from racing import ROOT,make_env,close_env,seed_all
from racing_v2 import atomic_json

def worker(args):
    out=Path(args.out).resolve();seed_all(args.seed)
    env=Monitor(ContinuousRace(make_env(args.track),0.0,seed=args.seed),str(out/'monitor.csv'))
    model=None;callback=None
    try:
        model=PPO.load(out/'starting_model.zip',env=env,device='cuda')
        assert getattr(model, 'motor_mapping', None) == 'full_identity_v1', 'Wrong action mapping'
        model.set_random_seed(args.seed)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        baseline=json.loads((out/'baseline.json').read_text())['summary']
        callback=Checkpoints(out,args.track,args.hours,baseline,offset=model.num_timesteps)
        atomic_json(out/'config.json',dict(track=args.track,hours=args.hours,
            start_steps=model.num_timesteps,learning_rate=model.learning_rate,seed=args.seed,
            initialization='resume latest full-motor checkpoint and optimizer; preserve historical best; no imitation or remapping',
            baseline='prior measured metrics for exact frozen source model; same validation seeds/protocol',
            random_start_probability=0.0,selection='fixed grid seeds 1000-1004; mean_score - 0.04 * collision episodes; improvement > 0.005'))
        model.learn(total_timesteps=1000000000,callback=callback,reset_num_timesteps=False)
        model.save(out/'final_model.zip');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc)))
        raise
    finally:close_env(env)

def launch(args):
    source=Path(args.source).resolve()
    for track in ('circle','austria'):
        assert (source/track/'best_model.zip').is_file()
        assert (source/track/'best_metrics.json').is_file()
        assert json.loads((source/track/'status.json').read_text())['state'] in ('completed','interrupted')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/f'full_motor_fixed_resume_{stamp}';out.mkdir();jobs=[];sources={}
    for track in ('circle','austria'):
        folder=out/track;folder.mkdir()
        model=source/track/'best_model.zip'
        latest=source/track/'interrupted_model.zip'
        shutil.copyfile(latest,folder/'starting_model.zip')
        atomic_json(folder/'resume_source.json',dict(path=str(latest),sha256=hashlib.sha256(latest.read_bytes()).hexdigest()))
        shutil.copyfile(model,folder/'best_model.zip')
        baseline={'grid':json.loads((source/track/'best_metrics.json').read_text())['grid']}
        atomic_json(folder/'best_metrics.json',baseline)
        sources[track]=dict(source=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest())
        atomic_json(folder/'baseline.json',dict(summary=baseline,**sources[track],
            protocol='reuse fixed grid 1000-1004 subset only; discard random-start metrics',reused_prior_evaluation=True))
        atomic_json(folder/'status.json',dict(state='starting'))
    for filename in ('racing_continuous_full_motor.py','train_full_motor_fixed_resume.py','fixed_start_selection.py'):
        shutil.copyfile(ROOT/filename,out/filename)
    atomic_json(out/'manifest.json',dict(sources=sources,hours=args.hours,seed=args.seed))
    for track in ('circle','austria'):
        with (out/f'{track}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--track',track,
                '--out',str(out/track),'--hours',str(args.hours),'--seed',str(args.seed)],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(track=track,pid=proc.pid))
    atomic_json(out/'launch.json',dict(jobs=jobs));print(out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['launch','worker'])
    parser.add_argument('--source');parser.add_argument('--out');parser.add_argument('--track',choices=['circle','austria'])
    parser.add_argument('--hours',type=float,default=24)
    parser.add_argument('--seed',type=int,default=73)
    args=parser.parse_args();torch.set_num_threads(2)
    if args.hours<=0:parser.error('hours must be positive')
    if args.command=='launch':launch(args)
    else:worker(args)



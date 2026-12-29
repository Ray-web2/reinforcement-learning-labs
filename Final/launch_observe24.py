"""User-requested full 24-hour continuation without pilot rejection."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from racing_v3 import train_phase, atomic_json, torch
from racing import ROOT


def worker(out, track):
    job = json.loads((out/'manifest.json').read_text())['tracks'][track]
    atomic_json(out/f'{track}_pipeline.json', dict(state='starting', track=track))
    try:
        train_phase(track, out/job['source'], out/track, job['baseline'],
                    'long', job['random_probability'], hours=24)
        atomic_json(out/f'{track}_pipeline.json', dict(state='completed', track=track,
            note='Best means best within this continuation; compare with frozen V2 before deployment.'))
    except BaseException as exc:
        atomic_json(out/f'{track}_pipeline.json', dict(state='failed', error=repr(exc)))
        raise


def launch():
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = ROOT/'runs'/f'observe24_{stamp}'
    out.mkdir()
    circle = ROOT/'runs/observe24_20261124_190216/circle'
    austria = ROOT/'runs/observe24_20261124_190216/austria'
    tracks = {}
    for track, model, metrics, probability in [
        ('circle', ROOT/'heldout_20261127/models/circle_new.zip', json.loads((circle/'best_metrics.json').read_text()), .15),
        ('austria', ROOT/'heldout_20261127/models/austria_new.zip', json.loads((austria/'best_metrics.json').read_text()), .1)]:
        target = out/f'{track}_starting.zip'
        shutil.copyfile(model, target)
        tracks[track] = dict(source=target.name, original_source=str(model),
            source_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            baseline=metrics, random_probability=probability)
    atomic_json(out/'manifest.json', dict(tracks=tracks, hours_each=24,
        started_taipei=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        note='24 elapsed hours including validation. No performance-based early stop. Resume weights and optimizer; reset simulator and random seed. Frozen V2 demo untouched.'))
    jobs = []
    for track in tracks:
        with (out/f'{track}.log').open('w') as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--out', str(out), '--track', track], cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        jobs.append(dict(track=track, pid=proc.pid))
    atomic_json(out/'launch.json', dict(jobs=jobs))
    print(json.dumps(dict(out=str(out), jobs=jobs)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out')
    p.add_argument('--track', choices=['circle','austria'])
    args = p.parse_args()
    torch.set_num_threads(2)
    worker(Path(args.out).resolve(), args.track) if args.track else launch()

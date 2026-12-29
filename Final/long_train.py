"""Launch two independent, bounded training jobs with stage evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent


def write_status(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def train_track(track, directory):
    folder = directory / track
    folder.mkdir(exist_ok=True)
    state = dict(track=track, phase='starting', stages=10, requested_steps_per_stage=100000,
                 seed=42, reward='shaped', manager_pid=os.getpid())
    status = folder / 'status.json'
    resume = None
    best = float('-inf')
    try:
        first_stage = 1
        # Recover fully trained and evaluated stages without repeating work.
        for completed in range(1, 11):
            checkpoint = folder / f'stage_{completed:02d}' / 'final_model.zip'
            evaluation = folder / f'eval_{completed:02d}.csv'
            progress = folder / f'stage_{completed:02d}' / 'progress.csv'
            if not (checkpoint.exists() and evaluation.exists() and progress.exists()):
                break
            with evaluation.open() as f:
                rows = list(csv.DictReader(f))
            with progress.open() as f:
                training_rows = list(csv.DictReader(f))
            if len(rows) != 5 or not training_rows or float(training_rows[-1]['time/total_timesteps']) < completed * 100000:
                break
            mean = sum(float(row['score']) for row in rows) / len(rows)
            if mean > best:
                best = mean
                # Windows-mounted files may reject copying Unix timestamps.
                shutil.copyfile(checkpoint, folder / 'best_model.zip')
                state.update(best_stage=completed, best_validation_score=best)
            resume = checkpoint
            first_stage = completed + 1
            state.update(completed_stages=completed, last_validation_score=mean)
        for stage in range(first_stage, 11):
            output = folder / f'stage_{stage:02d}'
            command = [sys.executable, str(ROOT / 'racing.py'), 'train', '--track', track,
                       '--reward', 'shaped', '--steps', '100000', '--rollout', '1024',
                       '--device', 'cuda', '--threads', '2', '--seed', '42', '--out', str(output)]
            if resume:
                command += ['--resume', str(resume)]
            state.update(phase='training', stage=stage, output=str(output))
            with (folder / f'train_{stage:02d}.log').open('w') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = process.pid
                write_status(status, state)
                if process.wait() != 0:
                    raise RuntimeError(f'Training stage {stage} failed; see train log')
            resume = output / 'final_model.zip'
            evaluation = folder / f'eval_{stage:02d}.csv'
            state.update(phase='evaluating', checkpoint=str(resume))
            with (folder / f'eval_{stage:02d}.log').open('w') as log:
                process = subprocess.Popen([sys.executable, str(ROOT / 'racing.py'), 'evaluate',
                    '--track', track, '--model', str(resume), '--episodes', '5', '--seed', '1000',
                    '--device', 'cuda', '--threads', '2', '--out', str(evaluation)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = process.pid
                write_status(status, state)
                if process.wait() != 0:
                    raise RuntimeError(f'Evaluation stage {stage} failed; see eval log')
            with evaluation.open() as f:
                scores = [float(row['score']) for row in csv.DictReader(f)]
            mean = sum(scores) / len(scores)
            if mean > best:
                best = mean
                shutil.copyfile(resume, folder / 'best_model.zip')
                state.update(best_stage=stage, best_validation_score=best)
            state.update(last_validation_score=mean, completed_stages=stage)
            write_status(status, state)
        state.update(phase='completed', child_pid=None)
    except Exception:
        state.update(phase='failed', error=traceback.format_exc(), child_pid=None)
    write_status(status, state)
    return state['phase']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--resume-run', type=Path)
    args = parser.parse_args()
    if args.worker:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(train_track, track, args.worker) for track in ['circle', 'austria']]
            results = [f.result() for f in futures]
        sys.exit(0 if all(r == 'completed' for r in results) else 1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    directory = args.resume_run.resolve() if args.resume_run else ROOT / 'runs' / f'long_{stamp}'
    if args.resume_run:
        if not (directory / 'launch.json').is_file():
            parser.error('resume-run must point to an existing run')
    else:
        directory.mkdir(parents=True)
    with (directory / 'manager.log').open('a') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(directory)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    manifest = dict(manager_pid=process.pid, directory=str(directory),
                    requested_steps_per_track=1000000, tracks=['circle', 'austria'],
                    validation_seeds=[1000,1001,1002,1003,1004],
                    note='Validation selects checkpoints; reserve different seeds for final testing.')
    write_status(directory / 'launch.json', manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

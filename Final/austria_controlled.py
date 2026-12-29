"""Sequential, equal-budget Austria trials with a fresh-seed promotion gate."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from racing_v3 import (MixedStart, Selection, acceptable, summarize, eval_model,
                       PPO, Monitor, configure, atomic_json, get_schedule_fn)
from racing_v2 import ServerAgent, torch, BaseCallback
from racing import ROOT, make_env, close_env, seed_all, score


class CollisionCost(MixedStart):
    def __init__(self, env, penalty):
        super().__init__(env, .1, 73)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # V2 already subtracts 2 on collision. Add only the difference, once.
        if info.get('training_end') == 'collision':
            reward -= self.penalty - 2.
        return obs, reward, terminated, truncated, info


def gate(candidate, baseline):
    return (acceptable(candidate, baseline)
            and candidate['grid']['collisions'] < baseline['grid']['collisions']
            and candidate['random']['collisions'] <= baseline['random']['collisions'])


class Progress(BaseCallback):
    def __init__(self, out, offset):
        super().__init__()
        self.out, self.offset = out, offset

    def _on_step(self):
        if self.n_calls % 1024 == 0:
            atomic_json(self.out/'status.json', dict(state='training',
                added_steps=self.num_timesteps-self.offset, target_steps=32768))
        return True


def train(source, out, penalty, baseline=None):
    out.mkdir()
    seed_all(73)
    env = Monitor(CollisionCost(make_env('austria'), penalty), str(out/'monitor.csv'))
    try:
        model = PPO.load(source, env=env, device='cuda')
        model.set_random_seed(73)
        model.learning_rate = 2.5e-5
        model.lr_schedule = get_schedule_fn(2.5e-5)
        model.ent_coef = .005
        model.set_logger(configure(str(out), ['stdout', 'csv', 'tensorboard']))
        model.save(out/'starting_model.zip')
        atomic_json(out/'config.json', dict(source=str(source), probability=.1,
            collision_penalty=penalty, learning_rate=2.5e-5, entropy=.005,
            training_seed=73, pilot_steps=32768 if baseline is None else None,
            hours=24 if baseline is not None else None))
        if baseline is None:
            callback = Progress(out, model.num_timesteps)
        else:
            model.save(out/'best_model.zip')
            atomic_json(out/'best_metrics.json', baseline)
            callback = Selection(out, 'austria', baseline, 'long', model.num_timesteps, hours=24)
        model.learn(total_timesteps=32768 if baseline is None else 1000000000,
                    callback=callback, reset_num_timesteps=False)
        model.save(out/'final_model.zip')
        if baseline is None:
            atomic_json(out/'status.json', dict(state='completed', added_steps=32768))
        else:
            callback.status('completed')
    except BaseException as exc:
        if 'model' in locals():
            model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json', dict(state='failed', error=repr(exc)))
        raise
    finally:
        close_env(env)


def confirmation(model_path, output):
    model = PPO.load(model_path, device='cpu')
    env = make_env('austria')
    rows = []
    try:
        for mode, start, count in [('grid', 6100, 10), ('random', 7100, 5)]:
            for seed in range(start, start+count):
                seed_all(seed)
                obs, info = env.reset(seed=seed, options={'mode': mode})
                initial = score(info)
                agent = ServerAgent(model)
                hit = False
                while True:
                    action, _ = agent.predict(obs)
                    obs, _, t, tr, info = env.step(action)
                    hit |= bool(info.get('wall_collision', False)) or len(info.get('collision_penalties', [])) > 0
                    if t or tr:
                        break
                rows.append(dict(mode=mode, seed=seed, score=score(info),
                    net_progress=score(info)-initial, collision=int(hit)))
                print(json.dumps(rows[-1]), flush=True)
        atomic_json(output, dict(summary=summarize(rows), episodes=rows))
    finally:
        close_env(env)


def confirm_subprocess(model, output):
    with output.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), 'confirm',
                        '--model', str(model), '--out', str(output)], check=True,
                       stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return json.loads(output.read_text())['summary']


def run(out):
    out.mkdir(parents=True)
    source = out/'frozen_v2.zip'
    shutil.copyfile(ROOT/'audit_20261120/models/austria.zip', source)
    atomic_json(out/'manifest.json', dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        trials=[dict(name='A_mixed10', collision_penalty=2), dict(name='B_collision6', collision_penalty=6)],
        decision_budget_per_trial=32768, note='B runs only if A fails promotion. Both restart from the same frozen V2. Confirmation seeds are selection data, not final test data.'))
    try:
        atomic_json(out/'pipeline.json', dict(state='baseline_evaluation'))
        baseline = eval_model('austria', source, out/'baseline.json')
        confirmation_baseline = None
        for name, penalty in [('A_mixed10', 2.), ('B_collision6', 6.)]:
            atomic_json(out/'pipeline.json', dict(state='short_training', trial=name))
            trial = out/name
            train(source, trial, penalty)
            atomic_json(out/'pipeline.json', dict(state='validation', trial=name))
            result = eval_model('austria', trial/'final_model.zip', trial/'validation.json')
            passed = gate(result, baseline)
            decision = dict(validation_passed=passed, baseline=baseline, candidate=result)
            if passed:
                atomic_json(out/'pipeline.json', dict(state='fresh_seed_confirmation', trial=name))
                if confirmation_baseline is None:
                    confirmation_baseline = confirm_subprocess(source, out/'confirmation_baseline.json')
                confirmed = confirm_subprocess(trial/'final_model.zip', trial/'confirmation.json')
                passed = gate(confirmed, confirmation_baseline)
                decision.update(confirmation_passed=passed, confirmation_baseline=confirmation_baseline,
                                confirmation_candidate=confirmed)
            atomic_json(trial/'decision.json', decision)
            if passed:
                atomic_json(out/'pipeline.json', dict(state='long_training', trial=name,
                            hours=24, started_unix=time.time()))
                train(trial/'final_model.zip', out/'long', penalty, baseline=result)
                atomic_json(out/'pipeline.json', dict(state='completed', selected_trial=name,
                    note='Independent final evaluation required; demo package unchanged.'))
                return
        atomic_json(out/'pipeline.json', dict(state='trials_rejected',
            note='Neither trial passed both gates. No long run launched; original demo retained.'))
    except BaseException as exc:
        atomic_json(out/'pipeline.json', dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['launch', 'run', 'confirm'])
    p.add_argument('--out')
    p.add_argument('--model')
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.command == 'confirm':
        confirmation(args.model, Path(args.out).resolve())
    elif args.command == 'run':
        run(Path(args.out).resolve())
    else:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
        out = ROOT/'runs'/f'austria_controlled_{stamp}'
        log_path = out.with_suffix('.log')
        with log_path.open('w') as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run', '--out', str(out)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(pid=proc.pid, out=str(out), log=str(log_path))))

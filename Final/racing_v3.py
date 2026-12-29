"""Conservative mixed-start fine tuning; frozen V2 remains the demo fallback."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from stable_baselines3.common.utils import get_schedule_fn
from racing_v2 import (PPO, torch, VisualRace, ServerAgent, BaseCallback,
                       Monitor, configure, atomic_json)
from racing import ROOT, make_env, close_env, seed_all, score


class MixedStart(VisualRace):
    def __init__(self, env, probability, seed):
        super().__init__(env, training=True)
        self.probability = probability
        self.start_rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        if kwargs.get('seed') is not None:
            self.start_rng = np.random.default_rng(kwargs['seed'])
        options = dict(kwargs.get('options') or {})
        options['mode'] = 'random' if self.start_rng.random() < self.probability else 'grid'
        kwargs['options'] = options
        return super().reset(**kwargs)


def summarize(rows):
    return {mode: dict(mean_score=float(np.mean([r['score'] for r in rows if r['mode']==mode])),
                       net_progress=float(np.mean([r['net_progress'] for r in rows if r['mode']==mode])),
                       collisions=sum(r['collision'] for r in rows if r['mode']==mode),
                       stalls=sum(r['net_progress'] < .1 for r in rows if r['mode']==mode))
            for mode in ('grid', 'random')}


def utility(result):
    return (result['grid']['mean_score'] + .25*result['random']['net_progress']
            - .04*result['grid']['collisions'] - .02*result['random']['collisions'])


def acceptable(candidate, baseline):
    return (candidate['grid']['mean_score'] >= .95*baseline['grid']['mean_score']
            and candidate['grid']['collisions'] <= baseline['grid']['collisions']
            and candidate['random']['net_progress'] >= .95*baseline['random']['net_progress']
            and candidate['random']['stalls'] <= baseline['random']['stalls'])


def evaluate(args):
    model = PPO.load(args.model, device='cpu')
    env = make_env(args.track)
    rows = []
    try:
        for mode, start in [('grid', 1000), ('random', 5000)]:
            for seed in range(start, start+5):
                seed_all(seed)
                obs, info = env.reset(seed=seed, options={'mode': mode})
                initial = score(info)
                agent = ServerAgent(model)
                collision = False
                while True:
                    action, _ = agent.predict(obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    collision |= bool(info.get('wall_collision', False)) or len(info.get('collision_penalties', [])) > 0
                    if terminated or truncated:
                        break
                rows.append(dict(mode=mode, seed=seed, score=score(info),
                                 net_progress=score(info)-initial, collision=int(collision)))
                print(json.dumps(rows[-1]), flush=True)
        atomic_json(Path(args.out), dict(summary=summarize(rows), episodes=rows))
    finally:
        close_env(env)


def eval_model(track, model, output, deadline=None):
    with output.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT/'racing_v3.py'), 'evaluate',
                        '--track', track, '--model', str(model), '--out', str(output)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=max(.1, deadline-time.time()) if deadline else None)
    return json.loads(output.read_text())['summary']


class Selection(BaseCallback):
    def __init__(self, out, track, baseline, phase, offset, hours=None, evaluator=eval_model):
        super().__init__()
        self.out, self.track, self.baseline, self.phase = out, track, baseline, phase
        self.offset = offset
        self.next_eval = offset + (8192 if phase=='pilot' else 50000)
        self.best = utility(baseline)
        self.passed = False
        self.stop_reason = None
        self.deadline = time.time()+hours*3600 if hours else None
        self.evaluator = evaluator

    def status(self, state, **extra):
        atomic_json(self.out/'status.json', dict(phase=self.phase, state=state,
                    decision_steps=self.num_timesteps, added_steps=self.num_timesteps-self.offset,
                    best_utility=self.best, pilot_passed=self.passed,
                    deadline_unix=self.deadline, stop_reason=self.stop_reason, **extra))

    def _on_step(self):
        if self.deadline and time.time() >= self.deadline:
            self.stop_reason = 'wall_time_limit'
            return False
        if self.n_calls % 1024 == 0:
            self.status('training')
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += 8192 if self.phase=='pilot' else 50000
        path = self.out/f'checkpoint_{self.num_timesteps}.zip'
        self.model.save(path)
        self.status('evaluating')
        try:
            result = self.evaluator(self.track, path, path.with_suffix('.json'), self.deadline)
        except subprocess.TimeoutExpired:
            self.stop_reason = 'wall_time_limit_during_validation'
            return False
        safe = acceptable(result, self.baseline)
        value = utility(result)
        for mode in ('grid', 'random'):
            for key, metric in result[mode].items():
                self.logger.record(f'eval/{mode}_{key}', metric)
        self.logger.record('eval/accepted', int(safe))
        self.logger.dump(self.num_timesteps)
        if safe and value > self.best + .005:
            self.best = value
            self.passed = True
            self.model.save(self.out/'best_model.zip')
            atomic_json(self.out/'best_metrics.json', result)
            if self.phase=='pilot':
                self.stop_reason = 'pilot_gate_passed'
                self.status('gate_passed', validation=result)
                return False
        self.status('training', validation=result, accepted=safe)
        return True


def train_phase(track, source, out, baseline, phase, probability, hours=None,
                learning_rate=2.5e-5, evaluator=eval_model):
    out.mkdir()
    seed_all(73)
    env = Monitor(MixedStart(make_env(track), probability, 73), str(out/'monitor.csv'))
    model = PPO.load(source, env=env, device='cuda')
    model.set_random_seed(73)
    # Explicitly replace both the stored rate and the active PPO schedule on resume.
    model.learning_rate = learning_rate
    model.lr_schedule = get_schedule_fn(learning_rate)
    model.ent_coef = .005
    model.set_logger(configure(str(out), ['stdout', 'csv', 'tensorboard']))
    model.save(out/'starting_model.zip')
    model.save(out/'best_model.zip')
    atomic_json(out/'best_metrics.json', baseline)
    atomic_json(out/'config.json', dict(track=track, source=str(source), phase=phase,
                random_start_probability=probability, seed=73, learning_rate=learning_rate,
                evaluator=evaluator.__name__,
                entropy_coefficient=.005, hours=hours, grid_seeds=list(range(1000,1005)),
                random_validation_seeds=list(range(5000,5005)),
                note='Training-only mixed reset. Original evaluation and V2 image/action interface.'))
    callback = Selection(out, track, baseline, phase, model.num_timesteps, hours, evaluator)
    try:
        model.learn(total_timesteps=32768 if phase=='pilot' else 1000000000,
                    callback=callback, reset_num_timesteps=False)
        model.save(out/'final_model.zip')
        callback.status('completed')
        return callback.passed
    except BaseException as exc:
        model.save(out/'interrupted_model.zip')
        callback.status('failed', error=repr(exc))
        raise
    finally:
        close_env(env)


def pipeline(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT/'audit_20261120/models'/f'{args.track}.zip'
    shutil.copyfile(source, out/'frozen_v2.zip')
    atomic_json(out/'pipeline.json', dict(state='baseline_evaluation', track=args.track))
    try:
        baseline = eval_model(args.track, out/'frozen_v2.zip', out/'baseline.json')
        probability = .15 if args.track=='circle' else .4
        atomic_json(out/'pipeline.json', dict(state='pilot', track=args.track, baseline=baseline))
        passed = train_phase(args.track, out/'frozen_v2.zip', out/'pilot', baseline, 'pilot', probability)
        if not passed:
            atomic_json(out/'pipeline.json', dict(state='pilot_rejected', track=args.track,
                        note='No candidate passed the gate in 32768 decisions; no long run started.'))
            return
        pilot_baseline = json.loads((out/'pilot/best_metrics.json').read_text())
        atomic_json(out/'pipeline.json', dict(state='long_training', track=args.track,
                    hours=24, pilot_metrics=pilot_baseline, started_unix=time.time()))
        train_phase(args.track, out/'pilot/best_model.zip', out/'long', pilot_baseline,
                    'long', probability, hours=24)
        atomic_json(out/'pipeline.json', dict(state='completed', track=args.track,
                    note='Frozen V2 demo package is unchanged; final held-out evaluation still required.'))
    except BaseException as exc:
        atomic_json(out/'pipeline.json', dict(state='failed', track=args.track, error=repr(exc)))
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['evaluate', 'pipeline'])
    parser.add_argument('--track', required=True, choices=['circle', 'austria'])
    parser.add_argument('--model')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args) if args.command=='evaluate' else pipeline(args)

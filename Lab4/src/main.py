
import argparse
import os
import time
import json
import random
from pathlib import Path
import numpy as np
import torch
from td3_agent_CarRacing import CarRacingTD3Agent

VARIANTS = {
    'baseline': {}, 'single_q': {'twin': False},
    'no_smoothing': {'smoothing': False}, 'delay1': {'update_freq': 1},
    'delay4': {'update_freq': 4}, 'noise005': {'exploration_noise': 0.05},
    'noise020': {'exploration_noise': 0.2}, 'reward_shaped': {'reward_mode': 'shaped'},
}

def run_experiments(args):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    for variant in VARIANTS:
        if (root / 'STOP_ALL').exists():
            break
        run = root / 'log' / f'{variant}_seed{args.seed}'
        run.mkdir(parents=True, exist_ok=True)
        with (run / 'console.log').open('a', buffering=1) as log:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                            '--variant', variant, '--steps', str(args.steps), '--seed', str(args.seed),
                            '--warmup', str(args.warmup), '--eval-interval', str(args.eval_interval),
                            '--eval-episodes', str(args.eval_episodes), '--logdir', str(run)],
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        if (root / 'STOP_ALL').exists():
            break
        checkpoint = run / 'best.pth'
        if not checkpoint.exists():
            checkpoint = run / 'latest.pth'
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--evaluate',
                        '--checkpoint', str(checkpoint), '--logdir', str(run/'test')],
                       cwd=root, check=True)


def run_timed(args):
    """Run sequential experiments until a wall-clock deadline, saving the final run."""
    import ctypes
    import subprocess
    import sys
    from datetime import datetime, timezone, timedelta
    root = Path(__file__).resolve().parents[1]
    deadline = time.time() + args.hours * 3600
    session_name = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    continuation = {}
    selected_variants = args.variants or list(VARIANTS)
    if args.continue_all:
        for variant in selected_variants:
            source = root/'log'/f'{variant}_seed42'/('best.pth' if args.start_best else 'latest.pth')
            if not source.exists():
                raise FileNotFoundError(source)
            continuation[variant] = source
    state = {'started': time.time(), 'deadline': deadline, 'hours': args.hours,
             'end_taipei': datetime.fromtimestamp(deadline, timezone(timedelta(hours=8))).isoformat(),
             'status': 'running'}
    status_path = root / 'schedule.json'
    if status_path.exists():
        (root/f'schedule_before_{session_name}.json').write_text(status_path.read_text())
    state.update(session=session_name, continue_all=args.continue_all, variants=selected_variants, start_best=args.start_best, record_tests=args.record_tests)
    status_path.write_text(json.dumps(state, indent=2))
    # Keep Windows awake while this user-requested training schedule is active.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    env = os.environ.copy()
    env['LAB4_DEADLINE'] = str(deadline)
    def evaluate(run):
        if deadline - time.time() < (600 if args.record_tests else 180):
            return
        checkpoint = run / 'best.pth'
        if not checkpoint.exists():
            checkpoint = run / 'latest.pth'
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--evaluate',
                        '--checkpoint', str(checkpoint), '--logdir', str(run/'test')] +
                       (['--video-dir', str(root/'videos'/run.name)] if args.record_tests else []),
                       cwd=root, env=env, check=True)
    try:
        if args.wait_pid:
            kernel = ctypes.windll.kernel32
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x00100000, False, args.wait_pid)
            if not handle:
                raise RuntimeError('Cannot attach to existing training process')
            try:
                while kernel.WaitForSingleObject(handle, 1000) == 258:
                    if time.time() >= deadline or (root/'STOP_ALL').exists():
                        (root/'log/baseline_seed42/STOP').touch()
            finally:
                kernel.CloseHandle(handle)
            if not (root/'STOP_ALL').exists():
                evaluate(root/'log/baseline_seed42')
        round_number = 0
        while time.time() < deadline and not (root/'STOP_ALL').exists():
            variants = selected_variants[1:] if args.wait_pid and round_number == 0 else selected_variants
            for variant in variants:
                if time.time() >= deadline or (root/'STOP_ALL').exists():
                    break
                suffix = f'_{session_name}_round{round_number+1}'
                run = root/'log'/f'{variant}_seed{args.seed + 1000 * (round_number+1)}{suffix}'
                run.mkdir(parents=True, exist_ok=False)
                extra = ['--checkpoint', str(continuation[variant]), '--continue-training'] if args.continue_all else []
                state.update(current_run=run.name)
                status_path.write_text(json.dumps(state, indent=2))
                with (run/'console.log').open('a', buffering=1) as log:
                    subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                                    '--variant', variant, '--steps', str(args.steps),
                                    '--seed', str(args.seed + 1000 * (round_number+1)), '--logdir', str(run)] + extra,
                                   cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                if args.continue_all:
                    continuation[variant] = run/'latest.pth'
                if not (root/'STOP_ALL').exists():
                    evaluate(run)
            round_number += 1
        state['status'] = 'stopped' if (root/'STOP_ALL').exists() else 'completed'
    except BaseException as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state['finished'] = time.time()
        status_path.write_text(json.dumps(state, indent=2))
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def run_demo_tuning(args):
    import ctypes
    import subprocess
    import sys
    from datetime import datetime, timezone, timedelta
    root = Path(__file__).resolve().parents[1]
    now = time.time()
    deadline = now + args.hours * 3600
    session = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    run = root/'log'/f'demo_delay1_{session}'
    run.mkdir(parents=True, exist_ok=False)
    source = Path(args.checkpoint).resolve() if args.checkpoint else root/'log/delay1_seed42/best.pth'
    if not source.is_file():
        raise FileNotFoundError(source)
    state = dict(status='running', started=now, deadline=deadline,
                 end_taipei=datetime.fromtimestamp(deadline, timezone(timedelta(hours=8))).isoformat(),
                 current_run=run.name, variants=['demo_delay1'], source_checkpoint=str(source))
    status = root/'schedule.json'
    if status.exists():
        (root/f'schedule_before_{session}.json').write_text(status.read_text())
    status.write_text(json.dumps(state,indent=2))
    env = os.environ.copy()
    env['LAB4_DEADLINE'] = str(deadline-1800)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with (run/'console.log').open('w',buffering=1) as log:
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--demo-tune',
                            '--checkpoint',str(source),'--steps','10000000','--seed',str(args.seed),
                            '--logdir',str(run)] + (['--batch-size',str(args.batch_size)] if args.batch_size else []),cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (root/'STOP_ALL').exists():
            state['phase']='held_out_evaluation'
            status.write_text(json.dumps(state,indent=2))
            env['LAB4_DEADLINE']=str(deadline)
            for label,checkpoint in [('candidate',run/'best.pth'),('original',source)]:
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--evaluate',
                                '--checkpoint',str(checkpoint),'--logdir',str(run/label),
                                '--seeds']+[str(x) for x in range(args.test_seed_start,args.test_seed_start+20)]+
                               ['--video-dir',str(root/'videos'/run.name/label)],
                               cwd=root,env=env,check=True)
        state['status']='stopped' if (root/'STOP_ALL').exists() else 'completed'
    except BaseException as error:
        state.update(status='failed',error=str(error))
        raise
    finally:
        state['finished']=time.time()
        status.write_text(json.dumps(state,indent=2))
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-experiments', action='store_true')
    parser.add_argument('--hours', type=float)
    parser.add_argument('--after-run')
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--continue-all', action='store_true')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS)
    parser.add_argument('--start-best', action='store_true')
    parser.add_argument('--record-tests', action='store_true')
    parser.add_argument('--continue-training', action='store_true')
    parser.add_argument('--demo-tune', action='store_true')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--test-seed-start', type=int, default=50000)
    parser.add_argument('--variant', choices=VARIANTS, default='baseline')
    parser.add_argument('--steps', type=int, default=200000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--logdir')
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--eval-interval', type=int, default=20)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--checkpoint')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(20000, 20010)))
    parser.add_argument('--video-dir')
    args = parser.parse_args()
    if args.after_run:
        root = Path(__file__).resolve().parents[1]
        pending = root/'pending_training.json'
        pending.write_text(json.dumps(dict(status='waiting', after_run=args.after_run,
                                           hours=args.hours, checkpoint=args.checkpoint), indent=2))
        while True:
            if (root/'STOP_ALL').exists():
                pending.write_text(json.dumps(dict(status='cancelled', after_run=args.after_run)))
                return
            state = json.loads((root/'schedule.json').read_text())
            if state.get('current_run') != args.after_run:
                raise RuntimeError('Active schedule changed; refusing overlapping training')
            if state.get('status') in ['completed', 'failed', 'stopped']:
                break
            time.sleep(30)
        pending.write_text(json.dumps(dict(status='starting', after_run=args.after_run, hours=args.hours),indent=2))
    if args.hours is not None:
        if args.hours <= 0:
            parser.error("--hours must be positive")
        if args.demo_tune:
            run_demo_tuning(args)
        else:
            run_timed(args)
        return
    if args.all_experiments:
        run_experiments(args)
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = dict(gpu=True, training_steps=args.steps, gamma=.99, tau=.005,
                  batch_size=32, warmup_steps=args.warmup, total_episode=100000,
                  lra=4.5e-5, lrc=4.5e-5, replay_buffer_capacity=5000,
                  logdir=args.logdir or f'log/{args.variant}_seed{args.seed}', update_freq=2,
                  eval_interval=args.eval_interval, eval_episode=args.eval_episodes,
                  twin=True, smoothing=True, exploration_noise=.1, reward_mode='original', seed=args.seed)
    config.update(VARIANTS[args.variant])
    if args.checkpoint:
        source_checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        stored = source_checkpoint['config']
        config['source_checkpoint'] = str(Path(args.checkpoint).resolve())
        config['source_steps'] = source_checkpoint.get('config', {}).get('source_steps', 0) + source_checkpoint['total_time_step']
        config['continue_training'] = args.continue_training
        for key in ['twin', 'smoothing', 'update_freq', 'exploration_noise', 'reward_mode']:
            config[key] = stored[key]
    if args.demo_tune and not args.evaluate:
        if not args.checkpoint:
            parser.error('--demo-tune requires a source --checkpoint')
        config.update(update_freq=1, twin=True, smoothing=True, reward_mode='original',
                      lra=1e-5, lrc=2e-5, batch_size=64, replay_buffer_capacity=20000,
                      warmup_steps=5000, exploration_noise=.1, noise_final=.03,
                      noise_decay_steps=500000, noise_scale=[1., .5, .015],
                      target_noise=.1, noise_clip=.25, continue_training=True,
                      initial_validation=True, validation_seeds=list(range(30000,30010)))
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error('--batch-size must be positive')
        config['batch_size'] = args.batch_size
    Path(config['logdir']).mkdir(parents=True, exist_ok=True)
    Path(config['logdir'], 'config.json').write_text(json.dumps(config, indent=2))
    agent = CarRacingTD3Agent(config)
    agent.env.action_space.seed(args.seed)
    print(f"Device: {agent.device}; variant: {'demo_delay1' if args.demo_tune else args.variant}; policy_delay: {config['update_freq']}; steps: {args.steps}", flush=True)
    if args.checkpoint:
        agent.load(args.checkpoint, resume_optimizers=args.continue_training and not args.demo_tune)
        if args.evaluate:
            saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            agent.total_time_step = saved['total_time_step']
    if args.evaluate:
        if not args.checkpoint:
            parser.error('--evaluate requires --checkpoint')
        try:
            agent.evaluate(args.seeds, args.video_dir, log_test=True)
        finally:
            agent.writer.close()
            agent.env.close()
            agent.test_env.close()
    else:
        agent.train()

if __name__ == '__main__':
    main()

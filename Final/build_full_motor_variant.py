"""Generate an isolated full-motor experiment from the frozen continuous implementation."""
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'racing_continuous.py').read_text(encoding='utf-8')
source = source.replace('return np.array([.2 + .4*a[0], a[1]], dtype=np.float32)', 'return a.copy()')
source = source.replace('return np.array([(action[0]-.2)/.4, action[1]], dtype=np.float32)', 'return np.asarray(action, dtype=np.float32).copy()')
start = source.index('def train(args):')
source = source[:start] + '''def convert_policy(model):
    # Old physical motor mean: .2 + .4 * old normalized mean.
    # Preserve the unsaturated Gaussian in physical units, then remove old clipping.
    with torch.no_grad():
        model.policy.action_net.weight[0].mul_(.4)
        model.policy.action_net.bias[0].mul_(.4).add_(.2)
        model.policy.log_std[0].add_(float(np.log(.4)))
    # Old Adam moments use the old parameter coordinates.
    model.policy.optimizer.state.clear()
    model.motor_mapping = 'full_identity_v1'


def train(args):
    out=Path(args.out).resolve();seed_all(args.seed)
    env=Monitor(ContinuousRace(make_env(args.track),.15 if args.track=='circle' else .1,seed=args.seed),str(out/'monitor.csv'))
    model=None
    try:
        model=PPO.load(out/'source_model.zip',env=env,device='cuda')
        if getattr(model,'motor_mapping',None):
            raise ValueError('Expected original restricted-motor source; refusing double conversion')
        convert_policy(model);model.set_random_seed(args.seed)
        model.save(out/'starting_model.zip');model.save(out/'best_model.zip')
        atomic_json(out/'config.json',dict(track=args.track,hours=args.hours,seed=args.seed,
            physical_motor=[-1,1],physical_steering=[-1,1],learning_rate=model.learning_rate,
            initialization='continuous best policy; affine motor head/std conversion; optimizer reset; NO imitation',
            caveat='Unclipping changes actions outside old bounds; baseline must be measured anew',
            random_start_probability=.15 if args.track=='circle' else .1))
        atomic_json(out/'status.json',dict(state='baseline_evaluation'))
        baseline=fresh_eval(args.track,out/'starting_model.zip',out/'baseline.json')
        atomic_json(out/'best_metrics.json',baseline)
        model.set_logger(configure(str(out),['stdout','csv','tensorboard']))
        callback=Checkpoints(out,args.track,args.hours,baseline,offset=model.num_timesteps)
        model.learn(total_timesteps=args.steps,callback=callback,reset_num_timesteps=False)
        model.save(out/'final_model.zip');callback.status('completed')
    except BaseException as exc:
        if model is not None:model.save(out/'interrupted_model.zip')
        atomic_json(out/'status.json',dict(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc)))
        raise
    finally:close_env(env)


def launch(args):
    import shutil
    source=Path(args.source).resolve()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/f'continuous_full_motor_{stamp}';out.mkdir();jobs=[];sources={}
    for track in ('circle','austria'):
        folder=out/track;folder.mkdir()
        path=source/track/'best_model.zip'
        # Snapshot active run safely; reject a concurrent save.
        for attempt in range(5):
            data=path.read_bytes()
            if hashlib.sha256(data).digest()==hashlib.sha256(path.read_bytes()).digest():
                import io,zipfile
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    assert archive.testzip() is None
                (folder/'source_model.zip').write_bytes(data)
                break
        else:raise RuntimeError('Source model changed while snapshotting')
        sources[track]=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())
        atomic_json(folder/'status.json',dict(state='starting'))
    shutil.copyfile(Path(__file__).resolve(),out/'racing_continuous_full_motor.py')
    atomic_json(out/'manifest.json',dict(sources=sources,hours=args.hours,seed=args.seed,
        note='Independent full motor experiment; existing training and demo preserved'))
    for track in ('circle','austria'):
        with (out/f'{track}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'train','--track',track,
                '--out',str(out/track),'--hours',str(args.hours),'--seed',str(args.seed)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(track=track,pid=proc.pid))
    atomic_json(out/'launch.json',dict(jobs=jobs));print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate','client','launch'])
    p.add_argument('--track',choices=['circle','austria']);p.add_argument('--model');p.add_argument('--out')
    p.add_argument('--url');p.add_argument('--source');p.add_argument('--hours',type=float,default=24)
    p.add_argument('--seed',type=int,default=76);p.add_argument('--steps',type=int,default=1000000000)
    args=p.parse_args();torch.set_num_threads(2)
    if args.hours<=0:p.error('hours must be positive')
    if args.command=='train':train(args)
    elif args.command=='evaluate':evaluate(args.track,args.model,Path(args.out).resolve())
    elif args.command=='client':connect(ContinuousAgent(PPO.load(args.model,device='cpu')),args.url)
    else:launch(args)
'''
# Imitation is deliberately absent from this experiment.
left=source.index('def initialize(')
right=source.index('class Checkpoints',left)
source=source[:left]+source[right:]
source=source.replace('Normalized motor is mapped to [-0.2, 0.6]; steering to [-1, 1].',
    'Full motor and steering [-1,1]. Resume continuous weights without imitation.')
source=source.replace('Continuous PPO: teacher feature transfer + action imitation, then online RL.',
    'Full-motor continuous PPO experiment: affine transfer then online RL.')
(root/'racing_continuous_full_motor.py').write_text(source,encoding='utf-8')

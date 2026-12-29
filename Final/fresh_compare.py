"""One independent OS process and fresh official environment per episode."""
import argparse,csv,hashlib,json,shutil,subprocess,sys
from pathlib import Path
from heldout_compare import evaluate,summarize,atomic_json,ROOT,torch

def worker(out,track,version):
    rows=[]
    try:
        for seed in range(8000,8020):
            ep=out/'episodes'/f'{track}_{version}_{seed}'
            ep.mkdir(parents=True)
            with (ep/'run.log').open('w') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'episode','--out',str(out),
                    '--track',track,'--version',version,'--seed',str(seed)],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            with (ep/f'{track}_{version}.csv').open() as f: rows.extend(csv.DictReader(f))
            with (out/f'{track}_{version}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            atomic_json(out/f'{track}_{version}_status.json',dict(state='evaluating',episodes=len(rows)))
        atomic_json(out/f'{track}_{version}_status.json',dict(state='completed',episodes=len(rows)))
    except BaseException as exc:
        atomic_json(out/f'{track}_{version}_status.json',dict(state='failed',episodes=len(rows),error=repr(exc)))
        raise

def launch(out):
    (out/'models').mkdir(parents=True,exist_ok=False)
    prior=ROOT/'heldout_20261127'
    manifest=json.loads((prior/'manifest.json').read_text())
    manifest.update(seeds=list(range(8000,8020)),protocol='Fresh process and environment for every episode',
        note='Frozen same old/new policies as prior comparison. New seeds, no tuning. Original noise and grid start. Not an HTTP latency test.')
    for track in ('circle','austria'):
        for version in ('old','new'):
            name=f'{track}_{version}'
            shutil.copyfile(prior/'models'/f'{name}.zip',out/'models'/f'{name}.zip')
            assert hashlib.sha256((out/'models'/f'{name}.zip').read_bytes()).hexdigest()==manifest['models'][name]['sha256']
    atomic_json(out/'manifest.json',manifest)
    jobs=[]
    for track in ('circle','austria'):
        for version in ('old','new'):
            with (out/f'{track}_{version}.log').open('w') as log:
                p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker',
                    '--out',str(out),'--track',track,'--version',version],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append(dict(track=track,version=version,pid=p.pid))
    atomic_json(out/'jobs.json',jobs);print(json.dumps(jobs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['launch','worker','episode','summarize'])
    p.add_argument('--out',required=True);p.add_argument('--track');p.add_argument('--version');p.add_argument('--seed',type=int)
    a=p.parse_args();torch.set_num_threads(2);out=Path(a.out).resolve()
    if a.command=='launch':launch(out)
    elif a.command=='worker':worker(out,a.track,a.version)
    elif a.command=='episode':evaluate(out/'episodes'/f'{a.track}_{a.version}_{a.seed}',a.track,a.version,
                                      seeds=[a.seed],model_dir=out/'models')
    else:summarize(out)

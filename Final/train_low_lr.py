"""24h lower-LR continuation, with a fresh physics world per validation episode."""
import argparse,json,subprocess,sys,time,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
from racing_v3 import train_phase,summarize,atomic_json,PPO,torch
from racing_v2 import ServerAgent
from racing import ROOT,make_env,close_env,seed_all,score

def evaluate(track,model_path,output):
    model=PPO.load(model_path,device='cpu');rows=[]
    for mode,start in [('grid',1000),('random',5000)]:
        for seed in range(start,start+5):
            seed_all(seed);env=make_env(track)
            try:
                seed_all(seed);obs,info=env.reset(seed=seed,options={'mode':mode})
                initial=score(info);agent=ServerAgent(model);hit=False;clean=0.
                while True:
                    action,_=agent.predict(obs)
                    obs,_,t,tr,info=env.step(action)
                    hit |= bool(info.get('wall_collision',False)) or len(info.get('collision_penalties',[]))>0
                    if not hit:clean=max(clean,score(info)-initial)
                    if t or tr:break
                row=dict(mode=mode,seed=seed,score=score(info),net_progress=score(info)-initial,
                         collision=int(hit),clean_full_lap=int(clean>=1),clean_two_laps=int(clean>=2))
                rows.append(row);print(json.dumps(row),flush=True)
            finally:close_env(env)
    result=summarize(rows)
    for mode in ('grid','random'):
        for metric in ('clean_full_lap','clean_two_laps'):
            result[mode][metric]=sum(r[metric] for r in rows if r['mode']==mode)
    atomic_json(output,dict(summary=result,episodes=rows,protocol='Fresh physics world every episode'))

def fresh_eval(track,model,output,deadline=None):
    with output.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'evaluate','--track',track,
            '--model',str(model),'--out',str(output)],cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT,
            timeout=max(.1,deadline-time.time()) if deadline else None)
    return json.loads(output.read_text())['summary']

def worker(out,track):
    state=out/f'{track}_pipeline.json'
    try:
        atomic_json(state,dict(state='fresh_baseline_evaluation'))
        source=out/f'{track}_starting.zip'
        baseline_path=out/f'{track}_baseline.json'
        baseline=(json.loads(baseline_path.read_text())['summary'] if baseline_path.exists()
                  else fresh_eval(track,source,baseline_path))
        atomic_json(state,dict(state='training',hours=24,started_unix=time.time()))
        train_phase(track,source,out/track,baseline,'long',.15 if track=='circle' else .1,
                    hours=24,learning_rate=1e-5,evaluator=fresh_eval)
        atomic_json(state,dict(state='completed'))
    except BaseException as exc:
        atomic_json(state,dict(state='failed',error=repr(exc)));raise

def launch():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'runs'/f'low_lr24_{stamp}';out.mkdir();models={}
    for track in ('circle','austria'):
        previous=ROOT/'runs/low_lr24_20261201_205711'/track
        source=previous/'best_model.zip'
        target=out/f'{track}_starting.zip';shutil.copyfile(source,target)
        models[track]=dict(source=str(source),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        atomic_json(out/f'{track}_baseline.json',dict(
            summary=json.loads((previous/'best_metrics.json').read_text()),
            protocol='Fresh physics world every episode',
            source=str(previous/'best_metrics.json'),
            model_sha256=models[track]['sha256'],
            note='Previously measured metrics for this exact saved best model, same validation protocol.'))
    atomic_json(out/'manifest.json',dict(models=models,learning_rate=1e-5,hours_each=24,
        validation='Fresh physics world per episode; grid 1000–1004, random 5000–5004',
        note='Continue prior best models and their measured baselines under the same protocol. Hours include periodic validation. No performance early stop; original demo unchanged.'))
    jobs=[]
    for track in models:
        with (out/f'{track}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--out',str(out),
                '--track',track],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(track=track,pid=proc.pid))
    atomic_json(out/'launch.json',dict(jobs=jobs));print(json.dumps(dict(out=str(out),jobs=jobs)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['launch','worker','evaluate'])
    p.add_argument('--track');p.add_argument('--model');p.add_argument('--out');a=p.parse_args();torch.set_num_threads(2)
    if a.command=='launch':launch()
    elif a.command=='worker':worker(Path(a.out).resolve(),a.track)
    else:evaluate(a.track,a.model,Path(a.out).resolve())

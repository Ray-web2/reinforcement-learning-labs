"""Continue both saved best policies for 24 elapsed hours, including validation."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
source=root/'runs/v2_long_20261119_144554'
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
out=root/'runs'/f'v2_24h_{stamp}'
out.mkdir(parents=True)
jobs=[]
for track in ['circle','austria']:
    old=source/track
    state=json.loads((old/'status.json').read_text())
    with (out/f'{track}.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(root/'racing_v2.py'),'train',
            '--track',track,'--steps','1000000000','--hours','24','--eval-every','25000',
            '--resume',str(old/'best_model.zip'),
            '--initial-best',str(state['best_validation_score']),
            '--out',str(out/track)],cwd=root,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    jobs.append(dict(track=track,pid=process.pid,out=str(out/track),
                     initial_best=state['best_validation_score']))
manifest=dict(jobs=jobs,hours_per_track=24,time_includes_validation=True,
              started_taipei=datetime.now(timezone(timedelta(hours=8))).isoformat(),
              source=str(source),note='Step ceiling is only a guard; wall clock controls the stop.')
(out/'launch.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))

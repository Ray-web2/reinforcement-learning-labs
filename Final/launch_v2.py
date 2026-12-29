"""Start bounded, independent long-training jobs in Linux background sessions."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
out=root/'runs'/f'v2_long_{stamp}'
out.mkdir(parents=True)
jobs=[]
for track in ['circle','austria']:
    with (out/f'{track}.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(root/'racing_v2.py'),'train',
            '--track',track,'--steps','500000','--eval-every','25000',
            '--out',str(out/track)],cwd=root,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    jobs.append(dict(track=track,pid=process.pid,out=str(out/track)))
manifest=dict(jobs=jobs,decision_steps_per_track=500000,action_repeat=4,
              maximum_environment_frames_per_track=2002944,
              evaluation_every_decisions=25000,evaluation_episodes=5)
(out/'launch.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))

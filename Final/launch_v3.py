"""Launch independent gated fine-tuning jobs; keep the previous demo package."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import subprocess
import sys

root = Path(__file__).resolve().parent
stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
out = root/'runs'/f'v3_mixed_{stamp}'
out.mkdir()
jobs = []
for track in ['austria', 'circle']:
    with (out/f'{track}.log').open('w') as log:
        p = subprocess.Popen([sys.executable, str(root/'racing_v3.py'), 'pipeline',
                              '--track', track, '--out', str(out/track)],
                             cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
    jobs.append(dict(track=track, pid=p.pid, out=str(out/track)))
manifest = dict(jobs=jobs, started_taipei=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                note='Each track must pass its pilot gate before its own 24-hour run starts.')
(out/'launch.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))

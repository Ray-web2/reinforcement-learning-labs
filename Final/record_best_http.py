"""Record frozen continuous best models via the unmodified TA HTTP server."""
import argparse,hashlib,json,re,shutil,subprocess,sys,time
from pathlib import Path
import requests
import cv2
import imageio_ffmpeg
from racing import ROOT,VENDOR

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--client',choices=['racing_continuous.py','racing_continuous_full_motor.py'],default='racing_continuous.py')
    a=p.parse_args();source=Path(a.source).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=dict(server_sha256=hashlib.sha256((VENDOR/'server.py').read_bytes()).hexdigest(),
        protocol='Unmodified newest TA server.py CLI, fixed default start, supplied default noise; one episode per map, no seed selection',models={})
    for track in ('circle','austria'):
        src=source/track/'best_model.zip';dst=out/f'{track}_recorded_model.zip'
        if not src.exists():src=source/f'{track}_model.zip'
        # Retry if training happens to replace a checkpoint while it is copied.
        for _ in range(5):
            before=hashlib.sha256(src.read_bytes()).hexdigest();shutil.copyfile(src,dst)
            after=hashlib.sha256(src.read_bytes()).hexdigest()
            if before==after==hashlib.sha256(dst.read_bytes()).hexdigest():break
        else:raise RuntimeError('Could not freeze stable model')
        manifest['models'][track]=dict(source=str(src),sha256=before)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for track,port in [('circle',33451),('austria',33452)]:
        scenario='circle_cw_competition_collisionStop' if track=='circle' else 'austria_competition'
        sid=f'315552041_{track}'
        with (out/f'{track}_server.log').open('w') as log:
            server=subprocess.Popen([sys.executable,'-u','server.py','--sid',sid,'--scenario',scenario,
                '--port',str(port),'--output-freq','5'],cwd=VENDOR,stdout=log,stderr=subprocess.STDOUT)
            try:
                url=f'http://127.0.0.1:{port}/'
                for _ in range(180):
                    if server.poll() is not None:raise RuntimeError('Server exited')
                    try:
                        if requests.get(url,timeout=1).ok:break
                    except requests.RequestException:pass
                    time.sleep(.5)
                else:raise TimeoutError('Server start timeout')
                with (out/f'{track}_client.log').open('w') as clientlog:
                    subprocess.run([sys.executable,'-u',str(ROOT/a.client),'client',
                        '--model',str(out/f'{track}_recorded_model.zip'),'--url',url],cwd=ROOT,
                        stdout=clientlog,stderr=subprocess.STDOUT,check=True,timeout=1800)
            finally:
                server.terminate()
                try:server.wait(timeout=10)
                except subprocess.TimeoutExpired:server.kill();server.wait()
        text=(out/f'{track}_server.log').read_text()
        names=re.findall(r'Video saved to (results/[^\n]+\.mp4)!',text)
        if not names:raise RuntimeError('No completed server video')
        raw=VENDOR/names[-1];shutil.copyfile(raw,out/f'{track}_raw.mp4')
        target=out/f'{track}_best.mp4'
        # Server stores RGB in OpenCV BGR writer and encodes 10 simulated fps at 30.
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-i',str(out/f'{track}_raw.mp4'),
            '-vf','colorchannelmixer=rr=0:rb=1:br=1:bb=0,setpts=3*PTS,fps=30',
            '-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],
            check=True,stdout=subprocess.DEVNULL,stderr=(out/f'{track}_encode.log').open('w'))
        lines=[line for line in text.splitlines() if line.startswith('>>>>>>>>')]
        last=lines[-1]
        result=dict(track=track,model_sha256=manifest['models'][track]['sha256'],final_server_line=last,
            score=float(re.search(r'_score([\d.-]+)\.mp4',names[-1]).group(1)),
            env_time=float(re.search(r'EnvTime: ([\d.]+)',last).group(1)),
            model_accumulated_seconds=float(re.search(r'AccTime: ([\d.]+)',last).group(1)),
            time_limit_exceeded='[Time Limit]' in text,
            collision_seen=any(re.search(r'Collision: [1-9]',line) or ('CollisionPenalties:' in line and bool(line.split('CollisionPenalties:')[1].strip())) for line in lines),
            video=str(target),protocol=manifest['protocol'])
        cap=cv2.VideoCapture(str(target));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        assert n>0 and fps>0
        cap.set(cv2.CAP_PROP_POS_FRAMES,n//2);ok,frame=cap.read();assert ok
        cv2.imwrite(str(out/f'{track}_preview.png'),frame);cap.release()
        result.update(video_frames=n,video_duration=n/fps)
        (out/f'{track}_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

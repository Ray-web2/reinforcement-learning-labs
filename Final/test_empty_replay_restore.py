import tempfile
from pathlib import Path
import torch
from stable_baselines3.common.callbacks import BaseCallback
from multitrack_sac_v4 import ProgressRace,resume_model,restore_complete,prepare_scenarios

torch.set_num_threads(2);prepare_scenarios()
class RestoreDuringCollection(BaseCallback):
    def __init__(self,out):super().__init__();self.out=out;self.triggered=False
    def _on_step(self):
        if self.n_calls==128:
            restore_complete(self.model,self.out)
            assert self.model.replay_buffer.size()==0
            self.triggered=True
        return True

env=ProgressRace(training=True,seed=394)
try:
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);model=resume_model(env,buffer_size=512,warmup=0)
        model.save(out/'best_model.zip');model.save_replay_buffer(out/'best_replay.pkl')
        callback=RestoreDuringCollection(out);before=model._n_updates
        model.learn(320,callback=callback,reset_num_timesteps=False)
        assert callback.triggered and model.replay_buffer.size()>64
        assert model._n_updates>before and model.refill_skips>0
        print('PASS: empty replay restored inside live rollout; refilled and resumed gradient updates without crash')
finally:env.close()

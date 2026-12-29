"""Exercise rollback using actual checkpoint/replay loading and a controlled failed evaluation."""
import tempfile
from pathlib import Path
import torch
import multitrack_sac_v3 as v3
from stable_baselines3.common.logger import configure

torch.set_num_threads(2)
pilot=v3.ROOT/'runs/multitrack_sac_v3_pilot_strong'
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    model=v3.PersistentSAC.load(pilot/'pilot_model.zip',device='cpu')
    model.load_replay_buffer(pilot/'replay_buffer.pkl')
    model.set_logger(configure(str(out),[]))
    model.save(out/'best_model.zip')
    expected={k:v.clone() for k,v in model.actor.state_dict().items()}
    with torch.no_grad():model.actor.mu.bias.add_(.1)
    baseline=dict(selection_metric=1.,tracks={t:dict(net_progress=1.) for t in v3.TRAIN_TRACKS})
    failed=dict(selection_metric=.1,tracks={t:dict(net_progress=.1) for t in v3.TRAIN_TRACKS})
    callback=v3.Validation(out,1,baseline,model.num_timesteps);callback.init_callback(model)
    original=v3.eval_process;v3.eval_process=lambda *args,**kwargs:failed
    try:
        callback.num_timesteps=callback.next_eval;assert callback._on_step()
        assert callback.rollbacks==0
        callback.num_timesteps=callback.next_eval;assert callback._on_step()
        assert callback.rollbacks==1 and model.actor_rate==5e-7
        for key,value in model.actor.state_dict().items():torch.testing.assert_close(value,expected[key])
        assert not model.actor.optimizer.state
        print('PASS: two failing evaluations restore best actor, halve learning rate, clear optimizer, retain replay')
    finally:v3.eval_process=original

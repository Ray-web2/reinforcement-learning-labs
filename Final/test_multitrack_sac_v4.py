import tempfile
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from multitrack_sac_v4 import ROOT,BoundedSAC,ProgressRace,resume_model,restore_complete,prepare_scenarios,atomic_json
torch.set_num_threads(2);prepare_scenarios()
out=ROOT/'runs/multitrack_sac_v4_pilot_final';out.mkdir(exist_ok=True)
env=Monitor(ProgressRace(training=True,seed=394),str(out/'monitor.csv'))
try:
    model=resume_model(env,buffer_size=2048,warmup=513)
    before=[p.detach().clone() for p in model.actor.parameters()]
    model.save(out/'starting_model.zip')
    model.learn(512,reset_num_timesteps=False)
    assert all(torch.equal(a,b) for a,b in zip(before,model.actor.parameters()))
    model.learn(1536,reset_num_timesteps=False)
    assert any(not torch.equal(a,b) for a,b in zip(before,model.actor.parameters()))
    obs,_=env.reset(seed=395)
    with torch.no_grad():
        _,log_std,_=model.actor.get_action_dist_params(torch.as_tensor(obs[None],device=model.device))
    np.testing.assert_allclose(log_std.exp().cpu().numpy(),np.exp(-3),atol=1e-7)
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    model.save(out/'pilot_model.zip')
    # Verify restoration of critic/target state and replay, not only actor weights.
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp);model.save(target/'best_model.zip');model.save_replay_buffer(target/'best_replay.pkl')
        expected={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
        replay_pos=model.replay_buffer.pos
        with torch.no_grad():
            model.actor.mu.bias.add_(.1)
            next(model.critic.parameters()).add_(.1)
            next(model.critic_target.parameters()).add_(.1)
        model.replay_buffer.pos=0
        restore_complete(model,target)
        for k,v in model.policy.state_dict().items():torch.testing.assert_close(v,expected[k])
        assert model.replay_buffer.pos==replay_pos
        assert model.actor_rate==1e-7
        assert model.critic_warmup_steps==model.num_timesteps+5000
    restored=BoundedSAC.load(out/'pilot_model.zip',device='cpu')
    a,_=model.predict(obs,deterministic=True);b,_=restored.predict(obs,deterministic=True)
    np.testing.assert_allclose(a,b,atol=1e-3)
    atomic_json(out/'result.json',dict(passed=True,added_steps=2048,fixed_latent_std=float(log_std.exp().mean()),
        checks=['actor warmup','actual actor/critic updates','fixed exploration std','complete policy/target/replay restore','save/load predictions']))
    print((out/'result.json').read_text(),flush=True)
finally:env.close()

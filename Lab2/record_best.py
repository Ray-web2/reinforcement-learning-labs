"""Record frozen Ms. Pac-Man policies; no training or weight writes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import sys

import gymnasium as gym
import ale_py
import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import dqn_agent_atari as implementation

def video_env(env_id, render=False, max_episode_steps=27000):
    gym.register_envs(ale_py)
    env = gym.make(env_id, frameskip=1, repeat_action_probability=.25,
                   render_mode='rgb_array', max_episode_steps=-1)
    env = gym.wrappers.AtariPreprocessing(env, frame_skip=4, screen_size=84,
        grayscale_obs=True, terminal_on_life_loss=False, scale_obs=False)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--algorithm', choices=['dqn','ddqn','dueling'], default='dqn')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20000)
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tree=ast.parse((ROOT/'src/main.py').read_text(encoding='utf-8-sig'))
    config=ast.literal_eval(next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='config' for t in n.targets)))
    config.update(gpu=False,num_envs=1,algorithm=args.algorithm,env_id='ALE/MsPacman-v5',
        mode='test',render=False,eval_epsilon=.01,replay_buffer_capacity=32,logdir=str(args.out/'events'))
    implementation.make_atari_env=video_env
    agent=implementation.AtariDQNAgent(config)
    torch.set_num_threads(1)
    sha=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    agent.behavior_net.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
    agent.behavior_net.eval()
    before={k:v.clone() for k,v in agent.behavior_net.state_dict().items()}
    results=[]
    try:
        for index in range(args.episodes):
            seed=args.seed+index
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            agent.test_env.action_space.seed(seed)
            obs,_=agent.test_env.reset(seed=seed)
            path=args.out/f'seed_{seed}.mp4'
            writer=imageio.get_writer(str(path),fps=15,codec='libx264',quality=8,
                macro_block_size=2,ffmpeg_params=['-movflags','+faststart'])
            total=0.; steps=0
            try:
                while True:
                    action=agent.decide_agent_actions(obs,.01,agent.test_env.action_space)
                    obs,reward,terminated,truncated,_=agent.test_env.step(action)
                    total+=float(reward); steps+=1
                    writer.append_data(agent.test_env.render())
                    if terminated or truncated: break
            finally:
                writer.close()
            results.append(dict(seed=seed,score=total,steps=steps,terminated=bool(terminated),
                truncated=bool(truncated),video=path.name))
            assert all(torch.equal(v,before[k]) for k,v in agent.behavior_net.state_dict().items())
            assert hashlib.sha256(args.weights.read_bytes()).hexdigest()==sha
            result=dict(algorithm=args.algorithm,checkpoint_sha256=sha,epsilon=.01,
                env='ALE/MsPacman-v5',episodes=results,weights_unchanged=True,fps=15)
            (args.out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(json.dumps(results[-1]),flush=True)
    finally:
        agent.env.close(); agent.test_env.close(); agent.writer.close()

if __name__=='__main__': main()

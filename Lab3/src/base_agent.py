import torch
import torch.nn as nn
import numpy as np
import os
import time
import json
from pathlib import Path
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.gae_replay_buffer import GaeSampleMemory
from replay_buffer.replay_buffer import ReplayMemory
from abc import ABC, abstractmethod

class PPOBaseAgent(ABC):
    def __init__(self, config):
        self.config = config
        self.gpu = config["gpu"]
        self.device = torch.device("cuda" if self.gpu and torch.cuda.is_available() else "cpu")
        self.total_time_step = 0
        self.training_steps = int(config["training_steps"])
        self.update_sample_count = int(config["update_sample_count"])
        self.discount_factor_gamma = config["discount_factor_gamma"]
        self.discount_factor_lambda = config["discount_factor_lambda"]
        self.clip_epsilon = config["clip_epsilon"]
        self.max_gradient_norm = config["max_gradient_norm"]
        self.batch_size = int(config["batch_size"])
        self.value_coefficient = config["value_coefficient"]
        self.entropy_coefficient = config["entropy_coefficient"]
        self.eval_interval = config["eval_interval"]
        self.eval_episode = config["eval_episode"]

        self.gae_replay_buffer = GaeSampleMemory({
            "horizon" : config["horizon"],
            "use_return_as_advantage": False,
            "agent_count": 1,
            })

        self.writer = SummaryWriter(config["logdir"])

    @abstractmethod
    def decide_agent_actions(self, observation, eval=False):
        """Return action, value and log probability; implemented by the subclass."""

    @abstractmethod
    def update(self):
        """Perform PPO optimization; implemented by the subclass."""

    def train(self):
        observation, _ = self.env.reset(seed=self.config["seed"])
        episode_reward, episode_len, episode_idx = 0., 0, 0
        started = time.monotonic()
        start_step = self.total_time_step
        budget = self.config.get("max_seconds", 0)
        if budget > 0:
            deadline = started + budget
        else:
            deadline = float("inf")
        self.training_deadline = deadline
        print(f"Training wall-clock budget: {budget} seconds", flush=True)
        try:
            while self.total_time_step < self.training_steps:
                if time.monotonic() >= deadline:
                    print("Time budget reached; saving final update.", flush=True)
                    break
                if self.total_time_step % 256 == 0 and (Path(self.writer.log_dir)/"STOP").exists():
                    print("STOP file found; saving checkpoint and exiting.", flush=True)
                    break
                action, value, logp = self.decide_agent_actions(observation)
                next_observation, reward, terminate, truncate, _ = self.env.step(int(action[0]))
                _, next_value, _ = self.decide_agent_actions(next_observation)
                done = terminate or truncate
                self.gae_replay_buffer.append(0, {
                    "observation": {"observation_2d": np.asarray(observation, dtype=np.uint8).copy()},
                    "action": int(action[0]), "reward": float(np.sign(reward)),
                    "value": float(value[0]), "logp_pi": float(logp[0]),
                    "done": bool(done), "terminated": bool(terminate),
                    "next_value": float(next_value[0]),
                })
                self.total_time_step += 1
                episode_reward += reward
                episode_len += 1
                if len(self.gae_replay_buffer) >= self.update_sample_count:
                    self.update()
                    self.gae_replay_buffer.clear_buffer()
                    self.writer.add_scalar("Train/Steps per second", (self.total_time_step-start_step)/max(time.monotonic()-started, 1), self.total_time_step)
                    self.save(Path(self.writer.log_dir)/"latest.pth")
                    self.writer.flush()
                    status = {"steps": self.total_time_step, "episodes_this_run": episode_idx,
                              "elapsed_seconds": time.monotonic()-started,
                              "budget_seconds": budget}
                    (Path(self.writer.log_dir)/"progress.json").write_text(json.dumps(status, indent=2))
                if done:
                    episode_idx += 1
                    self.writer.add_scalar("Train/Episode Reward", episode_reward, self.total_time_step)
                    self.writer.add_scalar("Train/Episode Len", episode_len, self.total_time_step)
                    print(f"step={self.total_time_step} episode={episode_idx} reward={episode_reward}", flush=True)
                    if episode_idx % self.eval_interval == 0 and time.monotonic() < deadline:
                        score = self.evaluate()
                        if np.isfinite(score):
                            self.writer.add_scalar("Evaluate/Episode Reward", score, self.total_time_step)
                        if score >= getattr(self, "best_score", -float("inf")):
                            self.best_score = score
                            self.save(Path(self.writer.log_dir)/"best.pth")
                    observation, _ = self.env.reset()
                    episode_reward, episode_len = 0., 0
                else:
                    observation = next_observation
            if len(self.gae_replay_buffer):
                self.update()
                self.gae_replay_buffer.clear_buffer()
        finally:
            self.save(Path(self.writer.log_dir)/"latest.pth")
            self.writer.flush()
            self.training_deadline = float("inf")

    def evaluate(self, episodes=None, video_dir=None):
        import imageio.v2 as imageio
        all_rewards = []
        for i in range(episodes or self.eval_episode):
            seed = self.config["seed"] + 10000 + i
            observation, _ = self.test_env.reset(seed=seed)
            total_reward, steps = 0., 0
            video = None
            if video_dir:
                Path(video_dir).mkdir(parents=True, exist_ok=True)
                video = imageio.get_writer(str(Path(video_dir)/f"episode_{i+1}_seed_{seed}.mp4"), fps=15, macro_block_size=2)
            try:
                while True:
                    if video:
                        video.append_data(self.test_env.render())
                    if time.monotonic() >= getattr(self, "training_deadline", float("inf")):
                        # Do not report an interrupted evaluation as a complete game.
                        self.last_evaluation = all_rewards
                        return float("nan")
                    action, _, _ = self.decide_agent_actions(observation, eval=True)
                    observation, reward, terminate, truncate, _ = self.test_env.step(int(action[0]))
                    total_reward += reward
                    steps += 1
                    if terminate or truncate:
                        if video:
                            video.append_data(self.test_env.render())
                        break
            finally:
                if video:
                    video.close()
            row = {"episode": i+1, "seed": seed, "reward": total_reward, "steps": steps}
            all_rewards.append(row)
            if self.config.get("record_eval_checkpoints", False):
                self.record_single_evaluation(row)
            print(row, flush=True)
        self.last_evaluation = all_rewards
        return float(np.mean([r["reward"] for r in all_rewards]))

    def record_single_evaluation(self, row):
        if row['reward'] <= getattr(self, 'best_single_score', -float('inf')):
            return
        self.best_single_score = row['reward']
        checkpoint = Path(self.writer.log_dir) / 'single_records' / f"step_{self.total_time_step}_seed_{row['seed']}_score_{row['reward']:g}.pth"
        self.save(checkpoint)
        record = dict(row, training_steps=self.total_time_step, checkpoint=str(checkpoint.resolve()))
        (Path(self.writer.log_dir) / 'best_single.json').write_text(json.dumps(record, indent=2))

    def save(self, save_path):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = save_path.with_suffix(".tmp")
        torch.save({"model": self.net.state_dict(), "optimizer": self.optim.state_dict(),
                    "total_time_step": self.total_time_step, "config": self.config,
                    "best_score": getattr(self, "best_score", -float("inf"))}, temporary)
        temporary.replace(save_path)

    def load(self, load_path):
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(checkpoint["model"])
        self.optim.load_state_dict(checkpoint["optimizer"])
        # Keep Adam's learned moments, but honor this run's configured learning rate.
        self.lr = self.config['learning_rate']
        for group in self.optim.param_groups:
            group['lr'] = self.lr
        self.total_time_step = checkpoint["total_time_step"]
        self.best_score = checkpoint.get("best_score", -float("inf"))

    def load_and_evaluate(self, load_path):
        self.load(load_path)
        return self.evaluate()

    def close(self):
        self.env.close()
        self.test_env.close()
        self.writer.close()

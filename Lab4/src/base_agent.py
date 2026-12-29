import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.replay_buffer import ReplayMemory
from abc import ABC, abstractmethod


class GaussianNoise:
	def __init__(self, dim, mu=None, std=None):
		self.mu = mu if mu else np.zeros(dim)
		self.std = np.ones(dim) * std if std else np.ones(dim) * .1
	
	def reset(self):
		pass

	def generate(self):
		return np.random.normal(self.mu, self.std)

class OUNoiseGenerator:
    def __init__(self, mean, std_dev, theta=0.3, dt=5e-2):
        self.theta = theta
        self.dt = dt
        self.mean = mean
        self.std_dev = std_dev

        self.x = None

        self.reset()

    def reset(self):
        self.x = np.zeros_like(self.mean.shape)

    def generate(self):
        self.x = (self.x
                  + self.theta * (self.mean - self.x) * self.dt
                  + self.std_dev * np.sqrt(self.dt) * np.random.normal(size=self.mean.shape))

        return self.x

class TD3BaseAgent(ABC):
	def __init__(self, config):
		self.gpu = config["gpu"]
		self.device = torch.device("cuda" if self.gpu and torch.cuda.is_available() else "cpu")
		self.total_time_step = 0
		self.training_steps = int(config["training_steps"])
		self.batch_size = int(config["batch_size"])
		self.warmup_steps = config["warmup_steps"]
		self.total_episode = config["total_episode"]
		self.eval_interval = config["eval_interval"]
		self.eval_episode = config["eval_episode"]
		self.gamma = config["gamma"]
		self.tau = config["tau"]
		self.update_freq = config["update_freq"]
	
		self.replay_buffer = ReplayMemory(int(config["replay_buffer_capacity"]))
		self.writer = SummaryWriter(config["logdir"])

	@abstractmethod
	def decide_agent_actions(self, state, sigma=0.0):
		### TODO ###
		"""Return an action in the environment's bounds."""
		pass

	@abstractmethod
	def update_behavior_network(self):
		### TODO ###
		"""Update critics and the delayed actor in the concrete agent."""
		pass

	@staticmethod
	def update_target_network(target_net, net, tau):#(taget_net, beh_net, 比例)
		# update target network by "soft" copying from behavior network
		for target, behavior in zip(target_net.parameters(), net.parameters()):
			target.data.copy_((1 - tau) * target.data + tau * behavior.data)#讓Target Network 會慢慢跟上 Behavior Network
	 
	def train(self):
		import json
		from pathlib import Path
		best = -float('inf')
		started = time.time()
		deadline = float(os.environ.get('LAB4_DEADLINE', 'inf'))
		try:
			if self.config.get('initial_validation', False):#中斷儲存
				best = self.evaluate()
				self.writer.add_scalar('Evaluate/Episode Reward', best, 0)
				self.save(os.path.join(self.writer.log_dir, 'best.pth'))
			for episode in range(self.total_episode):
				state, _ = self.env.reset(seed=self.config['seed'] + episode)
				total_reward = raw_reward = 0.0
				for t in range(1000):#每場最多1000step
					if self.total_time_step < self.warmup_steps and not self.config.get('continue_training', False):#warmup=1000
						action = self.env.action_space.sample()
					else:
						sigma = max(self.config.get('noise_final', self.config['exploration_noise']), self.config['exploration_noise'] * (1 - self.total_time_step / self.config.get('noise_decay_steps', self.training_steps)))#隨著 Training Steps 增加，Sigma 線性降低，但不會低於設定的最低值。
						action = self.decide_agent_actions(state, sigma=sigma)
					next_state, reward, terminated, truncated, info = self.env.step(action)
					self.replay_buffer.append(state, action, [reward / 10], next_state, [float(terminated)])
					self.total_time_step += 1
					if self.total_time_step >= self.warmup_steps and len(self.replay_buffer) >= self.batch_size:
						self.update()
					total_reward += reward#原始Reward
					raw_reward += info['original_reward']#自己的reward func
					state = next_state
					if self.total_time_step % 100 == 0:
						status = dict(step=self.total_time_step, gradient_steps=self.gradient_steps,
						              episode=episode+1, elapsed_seconds=time.time()-started, device=str(self.device))
						Path(self.writer.log_dir, 'status.json').write_text(json.dumps(status, indent=2))
					if terminated or truncated or self.total_time_step >= self.training_steps or time.time() >= deadline:
						break
				self.writer.add_scalar('Train/Episode Reward', total_reward, self.total_time_step)
				self.writer.add_scalar('Train/Original Reward', raw_reward, self.total_time_step)
				print(f'Step: {self.total_time_step} Episode: {episode+1} Length: {t+1} Reward: {total_reward:.2f} Original: {raw_reward:.2f}', flush=True)
				if (episode + 1) % self.eval_interval == 0 and time.time() < deadline:
					avg = self.evaluate()
					self.writer.add_scalar('Evaluate/Episode Reward', avg, self.total_time_step)
					if avg > best:
						best = avg
						self.save(os.path.join(self.writer.log_dir, 'best.pth'))
				self.save(os.path.join(self.writer.log_dir, 'latest.pth'))
				self.writer.flush()
				if self.total_time_step >= self.training_steps or time.time() >= deadline or Path(self.writer.log_dir, 'STOP').exists():
					break
		finally:
			self.save(os.path.join(self.writer.log_dir, 'latest.pth'))
			self.writer.close()
			self.env.close()
			self.test_env.close()

	def evaluate(self, seeds=None, video_dir=None, log_test=False):
		import json
		from pathlib import Path
		seeds = list(seeds) if seeds is not None else self.config.get('validation_seeds', list(range(10000, 10000+self.eval_episode)))
		results = []
		for seed in seeds:
			if time.time() >= float(os.environ.get('LAB4_DEADLINE', 'inf')):
				break
			state, _ = self.test_env.reset(seed=seed)
			score = 0.0
			video = None
			if video_dir:
				import imageio.v2 as imageio
				Path(video_dir).mkdir(parents=True, exist_ok=True)
				video = imageio.get_writer(str(Path(video_dir, f'seed_{seed}.mp4')), fps=50)
			try:
				for t in range(1000):
					state, reward, terminated, truncated, _ = self.test_env.step(self.decide_agent_actions(state))
					score += reward
					if video:
						video.append_data(self.test_env.render())
					if terminated or truncated:
						break
			finally:
				if video:
					video.close()
			results.append(dict(seed=seed, reward=score, length=t+1))
			print(f'Evaluation seed={seed} reward={score:.2f}', flush=True)
		if not results:
			return float('nan')
		avg = float(np.mean([x['reward'] for x in results]))
		path = Path(self.writer.log_dir, f'evaluation_{self.total_time_step}.json')
		path.write_text(json.dumps(dict(mean=avg, episodes=results), indent=2))
		if log_test:
			for i, result in enumerate(results, start=1):
				self.writer.add_scalar('Test/Episode Reward', result['reward'], i)
				self.writer.add_scalar('Test/Seed', result['seed'], i)
			self.writer.add_scalar('Test/Mean Reward', avg, self.total_time_step)
			self.writer.add_scalar('Test/Std Reward', float(np.std([r['reward'] for r in results])), self.total_time_step)
			self.writer.flush()
		return avg

	def save(self, save_path):
		payload = {name: getattr(self, name).state_dict() for name in
		           ['actor_net', 'critic_net1', 'critic_net2', 'target_actor_net',
		            'target_critic_net1', 'target_critic_net2', 'actor_opt', 'critic_opt1', 'critic_opt2']}
		payload.update(config=self.config, total_time_step=self.total_time_step, gradient_steps=self.gradient_steps)
		torch.save(payload, save_path + '.tmp')
		os.replace(save_path + '.tmp', save_path)

	def load(self, load_path, resume_optimizers=False):
		checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
		for name in ['actor_net', 'critic_net1', 'critic_net2', 'target_actor_net',
		             'target_critic_net1', 'target_critic_net2']:
			getattr(self, name).load_state_dict(checkpoint[name])

		if resume_optimizers:
			for name in ['actor_opt', 'critic_opt1', 'critic_opt2']:
				getattr(self, name).load_state_dict(checkpoint[name])
			self.gradient_steps = checkpoint['gradient_steps']

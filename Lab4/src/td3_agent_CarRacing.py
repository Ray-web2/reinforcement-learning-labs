import torch
import torch.nn as nn
import numpy as np
from base_agent import TD3BaseAgent
from models.CarRacing_model import ActorNetSimple, CriticNetSimple
from environment_wrapper.CarRacingEnv import CarRacingEnvironment
import random
from base_agent import OUNoiseGenerator, GaussianNoise

class CarRacingTD3Agent(TD3BaseAgent):
	def __init__(self, config):
		super(CarRacingTD3Agent, self).__init__(config)
		# initialize environment
		self.config = config
		self.gradient_steps = 0
		self.env = CarRacingEnvironment(N_frame=4, test=False, reward_mode=config.get("reward_mode", "original"))
		self.test_env = CarRacingEnvironment(N_frame=4, test=True)
		
		# behavior network
		self.actor_net = ActorNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.critic_net1 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.critic_net2 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.actor_net.to(self.device)
		self.critic_net1.to(self.device)
		self.critic_net2.to(self.device)
		# target network
		self.target_actor_net = ActorNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_critic_net1 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_critic_net2 = CriticNetSimple(self.env.observation_space.shape[0], self.env.action_space.shape[0], 4)
		self.target_actor_net.to(self.device)
		self.target_critic_net1.to(self.device)
		self.target_critic_net2.to(self.device)
		self.target_actor_net.load_state_dict(self.actor_net.state_dict())
		self.target_critic_net1.load_state_dict(self.critic_net1.state_dict())
		self.target_critic_net2.load_state_dict(self.critic_net2.state_dict())
		
		# set optimizer
		self.lra = config["lra"]
		self.lrc = config["lrc"]
		
		self.actor_opt = torch.optim.Adam(self.actor_net.parameters(), lr=self.lra)
		self.critic_opt1 = torch.optim.Adam(self.critic_net1.parameters(), lr=self.lrc)
		self.critic_opt2 = torch.optim.Adam(self.critic_net2.parameters(), lr=self.lrc)

		# choose Gaussian noise or OU noise

		# noise_mean = np.full(self.env.action_space.shape[0], 0.0, np.float32)
		# noise_std = np.full(self.env.action_space.shape[0], 1.0, np.float32)
		# self.noise = OUNoiseGenerator(noise_mean, noise_std)

		# self.noise = GaussianNoise(self.env.action_space.shape[0], 0.0, 1.0)
		
	
	def decide_agent_actions(self, state, sigma=0.0, brake_rate=0.015):
		### TODO ###
		with torch.no_grad():
			state = torch.as_tensor(state, device=self.device).unsqueeze(0)
			action = self.actor_net(state).cpu().numpy()[0]
		if sigma:#action = actor_net(state) + sigma * noise
			action = action + np.random.normal(0, sigma, size=3) * np.asarray(self.config.get('noise_scale', [1, 1, 1]))#sigma越大干擾動作越大
		return np.clip(action, [-1, 0, 0], [1, 1, 1]).astype(np.float32)#限制 Action 範圍

	def update(self):
		self.gradient_steps += 1
		self.update_behavior_network()
		if self.gradient_steps % self.update_freq == 0:
			for target, source in [(self.target_actor_net, self.actor_net), (self.target_critic_net1, self.critic_net1), (self.target_critic_net2, self.critic_net2)]:
				self.update_target_network(target, source, self.tau)

	def update_behavior_network(self):
		### TODO ###
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		with torch.no_grad():
			next_action = self.target_actor_net(next_state)
			if self.config.get('smoothing', True):
				scale = next_action.new_tensor(self.config.get('noise_scale', [1, 1, 1]))
				noise = (torch.randn_like(next_action) * self.config.get('target_noise', 0.2)).clamp(-self.config.get('noise_clip', 0.5), self.config.get('noise_clip', 0.5)) * scale
				next_action = next_action + noise
			low = next_action.new_tensor([-1, 0, 0])
			next_action = torch.maximum(low, next_action.clamp(max=1))
			q_next = self.target_critic_net1(next_state, next_action)
			if self.config.get('twin', True):
				q_next = torch.minimum(q_next, self.target_critic_net2(next_state, next_action))
			target = reward + self.gamma * (1 - done) * q_next
		critics = [(self.critic_net1, self.critic_opt1)]
		if self.config.get('twin', True):
			critics.append((self.critic_net2, self.critic_opt2))
		for i, (critic, opt) in enumerate(critics):
			loss = nn.functional.mse_loss(critic(state, action), target)
			if not torch.isfinite(loss):
				raise FloatingPointError('Non-finite critic loss')
			opt.zero_grad(set_to_none=True)
			loss.backward()
			opt.step()
			if self.gradient_steps % 100 == 0:
				self.writer.add_scalar(f'Loss/Critic{i+1}', loss.item(), self.total_time_step)
		if self.gradient_steps % self.update_freq == 0:
			self.critic_net1.requires_grad_(False)
			loss = -self.critic_net1(state, self.actor_net(state)).mean()
			self.actor_opt.zero_grad(set_to_none=True)
			loss.backward()
			self.actor_opt.step()
			self.critic_net1.requires_grad_(True)
			if self.gradient_steps % 100 == 0:
				self.writer.add_scalar('Loss/Actor', loss.item(), self.total_time_step)

import torch
import torch.nn as nn
import numpy as np
import os
import time
import random
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.replay_buffer import ReplayMemory
from abc import ABC, abstractmethod


class DQNBaseAgent(ABC):
	def __init__(self, config):
		# 固定seed
		self.num_envs = config["num_envs"]
		self.seed = config["seed"]
		self.test_seed = config["test_seed"]
		self.env_id = config["env_id"]
		self.best_score = -float("inf")
		self.gpu = config["gpu"]
		self.device = torch.device("cuda" if self.gpu and torch.cuda.is_available() else "cpu")
		self.total_time_step = 0
		self.training_steps = int(config["training_steps"])
		self.batch_size = int(config["batch_size"])
		self.epsilon = 1.0
		self.eps_min = config["eps_min"]
		self.eps_decay = config["eps_decay"]
		self.eval_epsilon = config["eval_epsilon"]
		self.warmup_steps = config["warmup_steps"]
		self.eval_interval = config["eval_interval"]
		self.eval_episode = config["eval_episode"]
		self.gamma = config["gamma"]
		self.update_freq = config["update_freq"]
		self.update_target_freq = config["update_target_freq"]
	
		self.replay_buffer = ReplayMemory(int(config["replay_buffer_capacity"]))
		self.writer = SummaryWriter(config["logdir"])

	@abstractmethod
	def decide_agent_actions(self, observation, epsilon=0.0, action_space=None):
		### TODO ###
		# get action from behavior net, with epsilon-greedy selection
		action = None
		return action
	
	def update(self):
		if self.total_time_step % self.update_freq == 0:
			self.update_behavior_network()
		if self.total_time_step % self.update_target_freq == 0:
			self.update_target_network()

	@abstractmethod
	def update_behavior_network(self):
		# sample a minibatch of transitions
		state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)
		### TODO ###
		# calculate the loss and update the behavior network
		

	def update_target_network(self):
		self.target_net.load_state_dict(self.behavior_net.state_dict())
	
	def epsilon_decay(self):
		self.epsilon -= (1 - self.eps_min) / self.eps_decay
		self.epsilon = max(self.epsilon, self.eps_min)

	def train(self):
		# 是否為平行化模式
		if self.num_envs > 1:
			return self.train_parallel()
		self.env.action_space.seed(self.seed)
		episode_idx = 0
		while self.total_time_step < self.training_steps:  #開始新的局
			observation, info = self.env.reset(seed=self.seed if episode_idx == 0 else None)
			episode_reward = 0
			episode_len = 0
			episode_idx += 1
			while self.total_time_step < self.training_steps:
				#選action
				if self.total_time_step < self.warmup_steps:
					# 新模型: epsilon=1; 載入權重模型: 保留原本的ε
					action = self.decide_agent_actions(observation, self.epsilon, self.env.action_space)
				else:
					action = self.decide_agent_actions(observation, self.epsilon, self.env.action_space)
					self.epsilon_decay()
				#執行action
				next_observation, reward, terminate, truncate, info = self.env.step(action)
				#儲存經驗	[(s,a,r,s',done)]
				self.replay_buffer.append(observation, [action], [reward], next_observation, [int(terminate)])

				#更新network
				self.total_time_step += 1
				if self.total_time_step >= self.warmup_steps and len(self.replay_buffer) >= self.batch_size:
					self.update()

				episode_reward += reward
				episode_len += 1
				
				if terminate or truncate:
					self.writer.add_scalar('Train/Episode Reward', episode_reward, self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', episode_len, self.total_time_step)
					print(f"[{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward}  episode len: {episode_len}  epsilon: {self.epsilon}")
					break
					
				observation = next_observation

			if episode_idx % self.eval_interval == 0:
				avg_score = self.evaluate()
				# 存best和latest模型
				if avg_score > self.best_score:
					self.best_score = avg_score
					self.save(os.path.join(self.writer.log_dir, "best.pth"))
				self.save(os.path.join(self.writer.log_dir, "latest.pth"))
				self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)

		# 訓練提前結束，也要進行評估並儲存模型。
		avg_score = self.evaluate()
		self.writer.add_scalar("Evaluate/Episode Reward", avg_score, self.total_time_step)
		if avg_score > self.best_score:
			self.best_score = avg_score
			self.save(os.path.join(self.writer.log_dir, "best.pth"))
		self.save(os.path.join(self.writer.log_dir, "latest.pth"))
		self.writer.flush()
	#玩 5 局 ，記錄每一局的 Reward，最後計算平均分數並回傳。
	def evaluate(self):
		print("==============================================")
		print("Evaluating...")
		all_rewards = []
		for i in range(self.eval_episode):
			observation, info = self.test_env.reset()#開始新的一局
			total_reward = 0
			while True:
				# Gymnasium 在 Human Mode執行 step() 時自動render。
				action = self.decide_agent_actions(observation, self.eval_epsilon, self.test_env.action_space)
				next_observation, reward, terminate, truncate, info = self.test_env.step(action)
				total_reward += reward
				if terminate or truncate:
					print(f"episode {i+1} reward: {total_reward}")
					all_rewards.append(total_reward)
					break

				observation = next_observation
			

		avg = sum(all_rewards) / self.eval_episode
		print(f"average score: {avg}")
		print("==============================================")
		return avg
	
	# save model
	def save(self, save_path):
		torch.save(self.behavior_net.state_dict(), save_path)

	# load model
	def load(self, load_path):
		self.behavior_net.load_state_dict(torch.load(load_path))

	# load model weights and evaluate
	def load_and_evaluate(self, load_path):
		self.load(load_path)
		self.evaluate()

	#多個環境同時執行
	def train_parallel(self):
		observation, info = self.env.reset(seed=self.seed)
		self.env.single_action_space.seed(self.seed)
		#初始化
		rewards = np.zeros(self.num_envs)
		lengths = np.zeros(self.num_envs, dtype=int)
		episode_idx = 0#紀錄完成遊戲的env
		next_eval = self.eval_interval#100
		while self.total_time_step < self.training_steps:#每一輪四個環境分別動一步
			#選action
			actions = []

			for obs in observation:#四個環境都選動作
				action = self.decide_agent_actions(obs,self.epsilon,self.env.single_action_space)
				actions.append(action)

			#執行action
			next_observation, reward, terminate, truncate, info = self.env.step(actions)
			for i in range(self.num_envs):#四個環境
				# SAME_STEP 會回傳自動 Reset 後的初始觀察畫面，但 Replay Buffer 需要的是上一局結束時的最後畫面。
				#檢查是否終局
				if terminate[i] or truncate[i]:
					final_observation = info['final_obs'][i]
				else:
					final_observation = next_observation[i]
				#存replay buffer	[(s,a,r,s',done)]
				self.replay_buffer.append(observation[i], [actions[i]], [reward[i]],final_observation, [int(terminate[i])])

				self.total_time_step += 1
				if self.total_time_step >= self.warmup_steps:
					self.epsilon_decay()
					if len(self.replay_buffer) >= self.batch_size:
						self.update()#檢查更新模型權重
				rewards[i] += reward[i]
				lengths[i] += 1
				if terminate[i] or truncate[i]:
					episode_idx += 1
					self.writer.add_scalar('Train/Episode Reward', rewards[i], self.total_time_step)
					self.writer.add_scalar('Train/Episode Len', lengths[i], self.total_time_step)
					print(f'[{self.total_time_step}/{self.training_steps}] env={i} reward={rewards[i]}')
					rewards[i], lengths[i] = 0, 0
			observation = next_observation#更新四個環境
			#檢查更新儲存權重
			if episode_idx >= next_eval:#避免跳過評估時機
				avg_score = self.evaluate()
				self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
				if avg_score > self.best_score:
					self.best_score = avg_score
					self.save(os.path.join(self.writer.log_dir, 'best.pth'))
				self.save(os.path.join(self.writer.log_dir, 'latest.pth'))
				next_eval = (episode_idx // self.eval_interval + 1) * self.eval_interval#100、200...
		#結束訓練的評估
		avg_score = self.evaluate()
		self.writer.add_scalar('Evaluate/Episode Reward', avg_score, self.total_time_step)
		if avg_score > self.best_score:
			self.best_score = avg_score
			self.save(os.path.join(self.writer.log_dir, 'best.pth'))
		self.save(os.path.join(self.writer.log_dir, 'latest.pth'))
		self.writer.flush()





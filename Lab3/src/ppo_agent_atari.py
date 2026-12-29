import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.gae_replay_buffer import GaeSampleMemory
from base_agent import PPOBaseAgent
from models.atari_model import AtariNet
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation


class AtariPPOAgent(PPOBaseAgent):
    def __init__(self, config):
        super(AtariPPOAgent, self).__init__(config)
        gym.register_envs(ale_py)
        ### TODO ###
        def make_env():
            env = gym.make(config["env_id"], frameskip=1,
                           repeat_action_probability=0.25, render_mode="rgb_array")
            env = AtariPreprocessing(env, noop_max=30, frame_skip=4,
                                     screen_size=84, grayscale_obs=True,
                                     terminal_on_life_loss=False, scale_obs=False)
            return FrameStackObservation(env, 4)
        ### TODO ###
        self.env = make_env()
        self.test_env = make_env()

        self.net = AtariNet(self.env.action_space.n)#9
        if config.get("acceleration_prior", False):####
            meanings = self.env.unwrapped.get_action_meanings()
            nn.init.orthogonal_(self.net.action_logits[-1].weight, 0.01)
            with torch.no_grad():
                for i, name in enumerate(meanings):
                    self.net.action_logits[-1].bias[i] = (
                        3.0 if name == "FIRE" else 1.0 if "FIRE" in name
                        else -1.0 if "DOWN" in name else 0.0)
                    
        self.net.to(self.device)
        self.lr = config["learning_rate"]
        self.update_count = config["update_ppo_epoch"]
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        
    def decide_agent_actions(self, observation, eval=False):
        ### TODO ###
        observation = torch.as_tensor(np.asarray(observation), device=self.device).unsqueeze(0) #(4, 84, 84)->(1, 4, 84, 84)
        if eval:
            with torch.no_grad():
                action, logp, value, _ = self.net(observation, eval=True)
        else:
            action, logp, value, _ = self.net(observation)

        return (action.detach().cpu().numpy(),value.detach().cpu().numpy(),logp.detach().cpu().numpy(),)#logp = 舊Policy當時有多大機率選擇這個動作（對數表示）


    def update(self):
        loss_counter = 0.0001
        total_surrogate_loss = 0
        total_v_loss = 0
        total_entropy = 0
        total_loss = 0

        batches = self.gae_replay_buffer.extract_batch(self.discount_factor_gamma, self.discount_factor_lambda)#收集的資料全部取出
        sample_count = len(batches["action"])
        batch_index = np.random.permutation(sample_count)#打亂順序
        
        observation_batch = {}
        for key in batches["observation"]:#key=observation2d
            observation_batch[key] = batches["observation"][key][batch_index]#(s0,s1,s2,s3)->(s2,s0,s3,s1)
        action_batch = batches["action"][batch_index]
        return_batch = batches["return"][batch_index]#target
        adv_batch = batches["adv"][batch_index]
        v_batch = batches["value"][batch_index]
        logp_pi_batch = batches["logp_pi"][batch_index]#舊 Policy 的 LogP

        for _ in range(self.update_count):#3
            for start in range(0, sample_count, self.batch_size):#(起始, 結束, 每次增加多少)
                ob_train_batch = {}#最多(128, 4, 84, 84)
                for key in observation_batch:
                    ob_train_batch[key] = observation_batch[key][start:start + self.batch_size]#[0:128]
                ac_train_batch = action_batch[start:start + self.batch_size]
                return_train_batch = return_batch[start:start + self.batch_size]
                adv_train_batch = adv_batch[start:start + self.batch_size]
                v_train_batch = v_batch[start:start + self.batch_size]
                logp_pi_train_batch = logp_pi_batch[start:start + self.batch_size]

                #訓練前的資料準備階段(CNN)
                ob_train_batch = torch.from_numpy(ob_train_batch["observation_2d"])#(128,4,84,84)
                ob_train_batch = ob_train_batch.to(self.device, dtype=torch.float32)
                ac_train_batch = torch.from_numpy(ac_train_batch)#(128,)
                ac_train_batch = ac_train_batch.to(self.device, dtype=torch.long)
                adv_train_batch = torch.from_numpy(adv_train_batch)
                adv_train_batch = adv_train_batch.to(self.device, dtype=torch.float32)
                logp_pi_train_batch = torch.from_numpy(logp_pi_train_batch)
                logp_pi_train_batch = logp_pi_train_batch.to(self.device, dtype=torch.float32)
                return_train_batch = torch.from_numpy(return_train_batch)
                return_train_batch = return_train_batch.to(self.device, dtype=torch.float32)

                ### TODO ###
                # calculate loss and update network
                _, logp, value, entropy = self.net(ob_train_batch, a=ac_train_batch)#處理約128筆資料

                # calculate policy loss
                ratio = (logp - logp_pi_train_batch).exp()#新 Policy 選擇某個 Action 的機率，是舊 Policy 的幾倍
                surrogate_loss = -torch.minimum(
                    ratio * adv_train_batch,
                    ratio.clamp(1-self.clip_epsilon, 1+self.clip_epsilon) * adv_train_batch
                ).mean()#調整 Action 的選擇機率(Policy)/避免更新幅度過大/clip

                # calculate value loss (1/N)*(v(s)-target)^2
                v_loss = nn.functional.mse_loss(value, return_train_batch)

                # calculate total loss
                entropy = entropy.mean()
                loss = surrogate_loss + self.value_coefficient*v_loss - self.entropy_coefficient*entropy #最小化a、v的loss且鼓勵entrophy
                ##
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")

                # update network
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_gradient_norm)
                self.optim.step()

                total_surrogate_loss += surrogate_loss.item()
                total_v_loss += v_loss.item()
                total_entropy += entropy.item()
                total_loss += loss.item()
                loss_counter += 1#一次約128筆

        self.writer.add_scalar('PPO/Loss', total_loss / loss_counter, self.total_time_step)
        self.writer.add_scalar('PPO/Surrogate Loss', total_surrogate_loss / loss_counter, self.total_time_step)
        self.writer.add_scalar('PPO/Value Loss', total_v_loss / loss_counter, self.total_time_step)
        self.writer.add_scalar('PPO/Entropy', total_entropy / loss_counter, self.total_time_step)
        print(f"Loss: {total_loss / loss_counter}\
            \tSurrogate Loss: {total_surrogate_loss / loss_counter}\
            \tValue Loss: {total_v_loss / loss_counter}\
            \tEntropy: {total_entropy / loss_counter}\
            ")
    




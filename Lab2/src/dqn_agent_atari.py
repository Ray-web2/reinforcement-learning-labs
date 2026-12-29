import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from base_agent import DQNBaseAgent
from models.atari_model import AtariNetDQN, AtariNetDueling
import gymnasium as gym  
import ale_py
import random
from functools import partial



def make_atari_env(env_id, render=False, max_episode_steps=27000):
     # 準備 Atari 遊戲環境
    gym.register_envs(ale_py)
    # 建立指定的 Atari 遊戲(MsPacman)
    env = gym.make(env_id, frameskip=1, repeat_action_probability=0.25,
                   render_mode='human' if render else None, max_episode_steps=-1)
    # 處理遊戲畫面：縮成 84×84 灰階影像
    env = gym.wrappers.AtariPreprocessing(
        env, frame_skip=4, screen_size=84, grayscale_obs=True,
        terminal_on_life_loss=False, scale_obs=False)
    # 把最近四張畫面組成一個 State
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
     # 限制每局最多 27000 Steps
    return gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)


class AtariDQNAgent(DQNBaseAgent):
    def __init__(self, config):
        super(AtariDQNAgent, self).__init__(config)
        self.algorithm = config['algorithm']
        torch.manual_seed(self.seed)#權重初始化隨機
        random.seed(self.seed)#replay buffer
        np.random.seed(self.seed)##
        torch.set_num_threads(4)

        ### TODO: initialize env  ###
        factory = partial(make_atari_env, config['env_id'],
                          max_episode_steps=config.get('max_episode_steps', 27000))
        if self.num_envs == 1:
            self.env = factory(render=config['render'] and config['mode'] == 'train')
        else:
            # 平行訓練：使用不同processe執行遊戲，但一起學習
            self.env = gym.vector.AsyncVectorEnv(
                [factory for _ in range(self.num_envs)], context='spawn',
                autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

        ### TODO: initialize test_env ###
        self.test_env = factory(render=config['render'])

        # [DUELING]或普通dqn分別定義network
        network = AtariNetDueling if self.algorithm == 'dueling' else AtariNetDQN
        # 建立 CNN
        self.behavior_net = network(self.test_env.action_space.n)
        self.behavior_net.to(self.device)
        self.target_net = network(self.test_env.action_space.n)
        self.target_net.to(self.device)
        self.target_net.load_state_dict(self.behavior_net.state_dict())
        self.lr = config['learning_rate']
        # 建立 Optimizer
        self.optim = torch.optim.Adam(self.behavior_net.parameters(), lr=self.lr, eps=1.5e-4)

    def decide_agent_actions(self, observation, epsilon=0.0, action_space=None):
        ### TODO: epsilon-greedy ###
        if random.random() < epsilon:#隨機
            action = action_space.sample()
        else:
            state = torch.as_tensor(np.asarray(observation), device=self.device).unsqueeze(0) #(1,4,84,84) batch size=1
            with torch.no_grad():
                q_values = self.behavior_net(state)#呼叫forward並且得到q_value
                best_action = q_values.argmax(dim=1)
                action = best_action.item()
        return action

    def update_behavior_network(self):
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size, self.device)

        ### TODO: Q-values, target, loss, optimizer ###
        q_value = self.behavior_net(state).gather(1, action.long())#抓出action的q_value
        with torch.no_grad():
            if self.algorithm == 'ddqn':
                #ddqn 由 Behavior Network選擇 Action，再由 Target Network評估該 Action 的 Q-value
                next_action = self.behavior_net(next_state).argmax(dim=1, keepdim=True)
                q_next = self.target_net(next_state).gather(1, next_action)
            else:
                q_next = self.target_net(next_state).max(dim=1, keepdim=True).values
            #如果遊戲在下一個狀態（next_state）結束，那 TD Target 就等於當前的 Reward，因為遊戲已經結束，不需要再考慮未來的 Reward
            q_target = reward + self.gamma * (1.0 - done) * q_next

        # TD 誤差的平方（Squared TD Error），將預測的 Q-value 與 TD Target 之間的差距平方
        criterion = nn.MSELoss()
        loss = criterion(q_value, q_target)
        self.writer.add_scalar('DQN/Loss', loss.item(), self.total_time_step)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

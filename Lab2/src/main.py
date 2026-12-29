from dqn_agent_atari import AtariDQNAgent

if __name__ == '__main__':
    config = {
        'gpu': True,
        'training_steps': 30000000,  #執行訓練步數，不是遊戲局數
        'gamma': 0.99,
        'batch_size': 32,
        'eps_min': 0.1,
        'warmup_steps': 20000,
        'eps_decay': 1000000,
        'eval_epsilon': 0.01,
        'replay_buffer_capacity': 100000,
        'logdir': '../runs/simple_parallel_30m_20261011/mspacman_dqn/',
        'update_freq': 4,
        'update_target_freq': 10000,
        'learning_rate': 0.0000625,
        'eval_interval': 100,  # Episodes.
        'eval_episode': 5,
        'env_id': 'ALE/MsPacman-v5',

        #  dqn / ddqn / dueling; parallel DQN: num_envs=4.
        'algorithm': 'dqn',
        'num_envs': 4,
        # [DEMO] train / test. Test載入模型權重，且不更新權重。
        'mode': 'train',
        'render': False,
        'checkpoint': '',  # ''的話從0開始
        'seed': 42,
        'test_seed': 20000,
    }
    agent = AtariDQNAgent(config)
    try:
        if config['mode'] == 'test':
            agent.load_and_evaluate(config['checkpoint'])
        else:
            # 測試模式  載入權重
            if config['checkpoint']:
                agent.load(config['checkpoint'])
                agent.update_target_network()
                agent.epsilon = agent.eps_min
                agent.best_score = agent.evaluate()
                agent.save(agent.writer.log_dir + '/best.pth')
                print('Warm start: new optimizer/replay; training_steps are additional steps.', flush=True)
            agent.train()
    #按 Ctrl+C 時
    except KeyboardInterrupt:
        # 如果正在訓練，就儲存當下的模型
        if config['mode'] == 'train':
            agent.save(agent.writer.log_dir + '/latest.pth')
        print('Stopped; latest weights saved.', flush=True)
    # 清理資源
    finally:
        agent.env.close()
        agent.test_env.close()
        agent.writer.close()

"""RL 2026 final project demo client.

At the demo:   python client_demo.py --code K7QX2   (or run it without --code and type the code)
Local test:    python client_demo.py --url http://127.0.0.1:5000

Put your own agent in the __main__ block at the bottom (replace RandomAgent).
Requirements: numpy, requests, gymnasium (same as the original client).
"""
import argparse
import time

import numpy as np
import requests

DEMO_URL = 'https://rldemo.yy-yang.com'  # if it cannot be reached: https://rldemo.cgi.lab.nycu.edu.tw


def connect(agent, url: str = 'http://localhost:5000'):
    """Run one episode. url is a server URL or a demo code (e.g. K7QX2)."""
    if '/' not in url and ':' not in url:  # a demo code
        url = f'{DEMO_URL}/{url.strip().upper()}'
    session = requests.Session()  # one connection for the whole episode: about 3x faster
    step, model_time, net_time = 0, 0.0, 0.0
    try:
        while True:
            t0 = time.perf_counter()
            data = session.get(url, timeout=30).json()
            if data.get('error'):
                break
            obs = np.array(data['observation'], dtype=np.uint8)
            t1 = time.perf_counter()
            action = np.asarray(agent.act(obs), dtype=float).tolist()
            t2 = time.perf_counter()
            data = session.post(url, json={'action': action}, timeout=120).json()
            if data.get('error'):
                break
            step += 1
            model_time += t2 - t1
            net_time += (t1 - t0) + (time.perf_counter() - t2)
            if data.get('terminal'):
                print(f'Episode finished after {step} steps.')
                return
            if step % 100 == 0:
                print(f'Step {step}: model {1000 * model_time / step:.1f} ms/step, '
                      f'network {1000 * net_time / step:.1f} ms/step')
        print(f'[ERROR] {data["error"]} (ask your TA)')
    except (requests.RequestException, ValueError) as e:
        print(f'[ERROR] connection problem: {e}\n'
              f'Run the client again with the same code: the episode goes on from where it stopped.')
    finally:
        session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--code', type=str, help='The demo code from your TA, e.g. K7QX2.')
    parser.add_argument('--url', type=str, help='Server URL for local tests, e.g. http://127.0.0.1:5000.')
    args = parser.parse_args()
    server = args.url or args.code or input('Enter demo code: ')

    # ----- Replace RandomAgent with your own agent (load your model here). -----
    class RandomAgent:
        def __init__(self, action_space):
            self.action_space = action_space

        def act(self, observation):
            return self.action_space.sample()

    # Initialize the RL Agent
    import gymnasium as gym

    your_agent = RandomAgent(
        action_space=gym.spaces.Box(low=np.array([-1, -1]), high=np.array([1, 1]), dtype=np.float32))

    connect(your_agent, url=server)

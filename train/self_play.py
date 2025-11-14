# train/self_play.py
# Minimal self-play loop: agent plays both sides, store trajectories for training
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.krk_env import KRKEnv
from agents.dqn_agent import DQNAgent

def self_play_rounds(n_rounds=100):
    env = KRKEnv()
    agent = DQNAgent()
    for _ in range(n_rounds):
        obs = env.reset()
        done=False
        while not done:
            legal = env.legal_actions()
            action = agent.select_action(obs, legal, epsilon=0.1)
            obs, r, done, info = env.step(action)

if __name__ == '__main__':
    self_play_rounds()

# train/train_ppo.py
# Starter script — PPO implementation left as a minimal runnable skeleton.
import os
import sys
import numpy as np

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.krk_env import KRKEnv
from agents.ppo_agent import PPOAgent

def train_dummy(episodes=1000):
    env = KRKEnv()
    agent = PPOAgent()
    for ep in range(episodes):
        obs = env.reset()
        done=False
        while not done:
            legal = env.legal_actions()
            mask = [False]*4096
            for a in legal: mask[a]=True
            action, value = agent.act(obs, np.array(mask))
            obs, r, done, info = env.step(action)
    print("PPO skeleton run complete.")

if __name__ == '__main__':
    train_dummy()

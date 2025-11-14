# train/train_dqn.py
import os
import sys
import random
import numpy as np
import torch

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.krk_env import KRKEnv
from agents.dqn_agent import DQNAgent
from tqdm import trange
import matplotlib.pyplot as plt
from viz.plots import plot_learning

def make_mask_from_actions(actions):
    m = np.zeros(4096, dtype=bool)
    m[actions] = True
    return m

def run_training(episodes=2000, device='cpu'):
    env = KRKEnv()
    agent = DQNAgent(device=device)
    epsilon_start = 1.0
    epsilon_final = 0.05
    epsilon_decay = 100000
    total_steps = 0
    losses = []
    rewards = []
    success_rates = []
    wins = 0
    for ep in trange(episodes):
        obs = env.reset(randomize=True)
        ep_reward = 0.0
        done = False
        while not done:
            legal = env.legal_actions()
            mask = make_mask_from_actions(legal)
            eps = epsilon_final + (epsilon_start - epsilon_final) * max(0, 1.0 - total_steps / epsilon_decay)
            act = agent.select_action(obs, legal, eps)
            next_obs, r, done, info = env.step(act)
            ep_reward += r
            next_legal = env.legal_actions() if not done else []
            mask_next = make_mask_from_actions(next_legal)
            # store: planes, side, action, reward, next_planes, next_side, done, legal_mask_next
            agent.store(obs['planes'], obs['side'], act, r, next_obs['planes'], next_obs['side'], 1.0 if done else 0.0, mask_next)
            l = agent.update(batch_size=64)
            if l: losses.append(l)
            obs = next_obs
            total_steps += 1
            if total_steps % 2000 == 0:
                agent.update_target()
        rewards.append(ep_reward)
        if 'term' in info and info['term']=='mate':
            wins += 1
        if ep % 50 == 0 and ep>0:
            sr = wins / 50.0
            success_rates.append(sr)
            print(f"Episode {ep} avg_reward {np.mean(rewards[-50:]):.2f} success_rate_recent {sr:.2f}")
            wins = 0
    # final save
    os.makedirs('models', exist_ok=True)
    torch.save(agent.net.state_dict(), 'models/dqn_net.pt')
    plot_learning(rewards, losses, success_rates)
    print("Training finished.")
    return agent

if __name__ == '__main__':
    run_training(episodes=2000, device='cpu')

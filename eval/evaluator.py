# eval/evaluator.py
import os
import sys
import numpy as np

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.krk_env import KRKEnv
import torch

def evaluate(agent_net, n_games=100):
    env = KRKEnv()
    wins = 0
    avg_len = 0
    for _ in range(n_games):
        obs = env.reset(randomize=True)
        done=False; steps=0
        while not done:
            legal = env.legal_actions()
            # mask legal
            planes = torch.tensor(obs['planes']).unsqueeze(0).float()
            side = torch.tensor([obs['side']]).float()
            with torch.no_grad():
                q = agent_net(planes, side).cpu().numpy().flatten()
            mask = np.zeros(4096, bool); mask[legal]=True
            q[~mask] = -1e9
            action = int(np.argmax(q))
            obs, r, done, info = env.step(action)
            steps += 1
            if steps > 500:
                break
        if 'term' in info and info['term']=='mate':
            wins += 1
        avg_len += steps
    return {'win_rate': wins / n_games, 'avg_len': avg_len / n_games}

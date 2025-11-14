# agents/alphazero.py
# Mini AlphaZero skeleton: provides a neural net architecture and MCTS placeholder.
# Full AlphaZero requires MCTS implementation + self-play loop; this file gives a starting point.

import torch
import torch.nn as nn
import numpy as np

class AZNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU())
        flat = 64*8*8 + 1
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat,512), nn.ReLU())
        self.policy = nn.Linear(512, 4096)
        self.value = nn.Linear(512,1)
    def forward(self, planes, side):
        x = self.conv(planes)
        x = x.view(x.size(0), -1)
        x = torch.cat([x, side.unsqueeze(1)], dim=1)
        x = self.fc(x)
        return self.policy(x), torch.tanh(self.value(x)).squeeze(-1)

# Placeholder MCTS; for real project implement UCT/PUCT and search
class MCTS:
    def __init__(self, net):
        self.net = net
    def search(self, env, n_sims=100):
        # Return a policy (probabilities over actions) and value
        legal = env.legal_actions()
        pi = np.zeros(4096, dtype=np.float32)
        if len(legal)==0:
            return pi, 0.0
        # naive uniform distribution on legal moves
        for a in legal: pi[a] = 1.0
        pi /= pi.sum()
        return pi, 0.0

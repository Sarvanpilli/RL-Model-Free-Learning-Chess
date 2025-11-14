# agents/dqn_agent.py
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple

Transition = namedtuple('Transition', ('state_planes','state_side','action','reward','next_planes','next_side','done','legal_mask_next'))

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(Transition(*args))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))
    def __len__(self):
        return len(self.buffer)

class DQNNet(nn.Module):
    def __init__(self):
        super().__init__()
        # input: 3 x 8 x 8 + side scalar
        self.conv = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU()
        )
        flat = 64*8*8 + 1
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 1024),
            nn.ReLU(),
            nn.Linear(1024, 4096)  # outputs Q for each from->to
        )
    def forward(self, planes, side):
        x = self.conv(planes)  # (B,64,8,8)
        x = x.view(x.size(0), -1)
        x = torch.cat([x, side.unsqueeze(1)], dim=1)
        return self.fc(x)

class DQNAgent:
    def __init__(self, device='cpu', lr=1e-4, gamma=0.99):
        self.device = device
        self.net = DQNNet().to(device)
        self.target = DQNNet().to(device)
        self.target.load_state_dict(self.net.state_dict())
        self.optim = optim.Adam(self.net.parameters(), lr=lr)
        self.replay = ReplayBuffer()
        self.gamma = gamma
        self.steps = 0
    
    def select_action(self, obs, legal_actions, epsilon):
        # obs: dict
        # legal_actions: list of ints
        if random.random() < epsilon:
            return random.choice(legal_actions)
        planes = torch.tensor(obs['planes']).unsqueeze(0).to(self.device)  # (1,3,8,8)
        side = torch.tensor([obs['side']], dtype=torch.float32).to(self.device)
        with torch.no_grad():
            q = self.net(planes, side).cpu().numpy().flatten()
        # mask illegal moves
        mask = np.zeros(4096, dtype=bool)
        mask[legal_actions] = True
        q[~mask] = -1e9
        return int(np.argmax(q))
    
    def store(self, *args):
        self.replay.push(*args)
    
    def update(self, batch_size=64):
        if len(self.replay) < batch_size:
            return 0.0
        self.steps += 1
        tr = self.replay.sample(batch_size)
        planes = torch.tensor(np.array(tr.state_planes), dtype=torch.float32).to(self.device)
        side = torch.tensor(np.array(tr.state_side), dtype=torch.float32).to(self.device)
        actions = torch.tensor(tr.action, dtype=torch.long).to(self.device)
        rewards = torch.tensor(tr.reward, dtype=torch.float32).to(self.device)
        next_planes = torch.tensor(np.array(tr.next_planes), dtype=torch.float32).to(self.device)
        next_side = torch.tensor(np.array(tr.next_side), dtype=torch.float32).to(self.device)
        dones = torch.tensor(tr.done, dtype=torch.float32).to(self.device)
        legal_mask_next = torch.tensor(np.array(tr.legal_mask_next), dtype=torch.bool).to(self.device)
        q_values = self.net(planes, side)
        q_selected = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        # compute target
        with torch.no_grad():
            q_next = self.target(next_planes, next_side)
            # mask illegal
            # set illegal to -1e9 so max ignores them
            q_next_masked = q_next.clone()
            q_next_masked[~legal_mask_next] = -1e9
            q_next_max = q_next_masked.max(dim=1)[0]
            target = rewards + self.gamma * (1.0 - dones) * q_next_max
        loss = nn.functional.mse_loss(q_selected, target)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        # periodic target update handled externally
        return loss.item()
    
    def update_target(self):
        self.target.load_state_dict(self.net.state_dict())

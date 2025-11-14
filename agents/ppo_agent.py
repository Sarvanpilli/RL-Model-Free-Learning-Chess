# agents/ppo_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class PPONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU())
        flat = 64*8*8 + 1
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat,512), nn.ReLU())
        self.policy_head = nn.Linear(512,4096)  # logits
        self.value_head = nn.Linear(512,1)
    def forward(self, planes, side):
        x = self.conv(planes)
        x = x.view(x.size(0), -1)
        x = torch.cat([x, side.unsqueeze(1)], dim=1)
        x = self.fc(x)
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value

class PPOAgent:
    def __init__(self, device='cpu', lr=3e-4):
        self.device = device
        self.net = PPONet().to(device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr)
    def act(self, obs, legal_mask, deterministic=False):
        planes = torch.tensor(obs['planes']).unsqueeze(0).to(self.device)
        side = torch.tensor([obs['side']], dtype=torch.float32).to(self.device)
        logits, value = self.net(planes, side)
        logits = logits.cpu().detach().numpy().flatten()
        logits[~legal_mask] = -1e9
        probs = np.exp(logits - logits.max())
        probs[~legal_mask] = 0.0
        probs = probs / (probs.sum() + 1e-12)
        if deterministic:
            action = int(np.argmax(probs))
        else:
            action = int(np.random.choice(len(probs), p=probs))
        return action, value.item()
    # training functions left as an exercise (skeleton)

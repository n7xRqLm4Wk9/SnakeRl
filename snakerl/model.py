"""Q-network definitions.

The default architecture is identical to the original notebook
(Linear 25->128->128->3 with ReLU) and keeps the parameter names
``f1.weight``, ``f1.bias``, ..., ``f3.bias`` so existing JSON exports and the
Pydroid 3 runner remain compatible.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F

from .env import N_ACTIONS, N_FEATURES


class QNetwork(nn.Module):
    def __init__(self, n_inputs: int = N_FEATURES, hidden: int = 128, n_actions: int = N_ACTIONS):
        super().__init__()
        self.n_inputs = n_inputs
        self.hidden = hidden
        self.n_actions = n_actions
        self.f1 = nn.Linear(n_inputs, hidden)
        self.f2 = nn.Linear(hidden, hidden)
        self.f3 = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f3(F.relu(self.f2(F.relu(self.f1(x)))))

    def architecture_dict(self) -> Dict:
        return {
            "type": "mlp",
            "input_size": self.n_inputs,
            "hidden_sizes": [self.hidden, self.hidden],
            "output_size": self.n_actions,
            "activation": "relu",
            "dueling": False,
        }


class DuelingQNetwork(nn.Module):
    """Optional dueling variant (disabled by default).

    It shares the f1/f2 trunk names with QNetwork but replaces the f3 head by
    separate value and advantage heads.  Use only after measuring a benefit.
    """

    def __init__(self, n_inputs: int = N_FEATURES, hidden: int = 128, n_actions: int = N_ACTIONS):
        super().__init__()
        self.n_inputs = n_inputs
        self.hidden = hidden
        self.n_actions = n_actions
        self.f1 = nn.Linear(n_inputs, hidden)
        self.f2 = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.f2(F.relu(self.f1(x))))
        value = self.value(h)
        advantage = self.advantage(h)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def architecture_dict(self) -> Dict:
        return {
            "type": "mlp_dueling",
            "input_size": self.n_inputs,
            "hidden_sizes": [self.hidden, self.hidden],
            "output_size": self.n_actions,
            "activation": "relu",
            "dueling": True,
        }


def build_network(hidden: int = 128, dueling: bool = False) -> nn.Module:
    return DuelingQNetwork(hidden=hidden) if dueling else QNetwork(hidden=hidden)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
    def forward(self, x):
        return F.relu(x + self.c2(F.relu(self.c1(x))))

class ConvQNetwork(nn.Module):
    """Fully-convolutional residual trunk; action scores at head neighbours."""
    def __init__(self, board_size=10, channels=32):
        super().__init__()
        self.board_size = board_size
        self.channels = channels
        self.stem = nn.Conv2d(9, channels, 3, padding=1)
        self.block = ResidualBlock(channels)
        self.head = nn.Conv2d(channels * 2 + 3, 1, 1)
    def forward(self, x):
        n=self.board_size; s=2*n+1
        grid=x[:,:9*s*s].reshape(-1,9,s,s)
        scalars=x[:,9*s*s:]
        h=self.block(F.relu(self.stem(grid)))
        pooled=h.mean(dim=(2,3),keepdim=True).expand_as(h)
        extra=scalars[:,:,None,None].expand(-1,-1,s,s)
        scores=self.head(torch.cat((h,pooled,extra),dim=1))[:,0]
        return torch.stack((scores[:,n-1,n],scores[:,n,n+1],scores[:,n,n-1]),dim=1)
    def architecture_dict(self):
        return {'type':'conv', 'channels':self.channels, 'board_size':self.board_size,
                'input_channels':9, 'scalar_features':3, 'dueling':False}

class ConvContextQNetwork(ConvQNetwork):
    """Same conv trunk as ConvQNetwork, with a nonlinear per-action head."""
    def __init__(self, board_size=10, channels=32):
        super().__init__(board_size, channels)
        self.head_hidden = nn.Conv2d(channels * 2 + 3, channels, 1)
        self.head = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        n = self.board_size
        s = 2 * n + 1
        grid = x[:, :9*s*s].reshape(-1, 9, s, s)
        scalars = x[:, 9*s*s:]
        h = self.block(F.relu(self.stem(grid)))
        pooled = h.mean(dim=(2, 3), keepdim=True).expand_as(h)
        extra = scalars[:, :, None, None].expand(-1, -1, s, s)
        features = torch.cat((h, pooled, extra), dim=1)
        scores = self.head(F.relu(self.head_hidden(features)))[:, 0]
        return torch.stack((scores[:, n-1, n], scores[:, n, n+1], scores[:, n, n-1]), dim=1)

    def architecture_dict(self):
        result = super().architecture_dict()
        result['type'] = 'conv_context'
        result['head'] = '1x1 convolution, ReLU, 1x1 convolution'
        return result

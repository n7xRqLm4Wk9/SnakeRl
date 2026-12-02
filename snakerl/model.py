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

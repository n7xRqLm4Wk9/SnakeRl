"""Double DQN agent with batched inference and conservative target updates."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .env import N_ACTIONS
from .model import build_network, ConvQNetwork, ConvContextQNetwork
from .board_observation import fatal_mask
from .replay import ReplayBuffer


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


class DQNAgent:
    def __init__(self, config, device: Optional[torch.device] = None):
        self.config = config
        self.device = device or resolve_device(config.device)
        if config.model_type not in ("mlp", "conv", "conv_context"):
            raise ValueError("model_type must be mlp, conv or conv_context")
        if config.model_type in ("conv", "conv_context") and config.dueling:
            raise ValueError("dueling is not supported for conv")
        make = (lambda: ConvContextQNetwork(config.env.board_size)) if config.model_type == "conv_context" else (lambda: ConvQNetwork(config.env.board_size)) if config.model_type == "conv" else (lambda: build_network(config.hidden_size, config.dueling))
        self.online = make().to(self.device)
        self.target = make().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr)
        self.updates = 0
        self.gamma = config.gamma
        self.n_step = config.n_step

    # --------------------------------------------------------------- acting
    @torch.no_grad()
    def q_values(self, states: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        was_training = self.online.training
        self.online.eval()
        values = self.online(tensor).cpu().numpy()
        if was_training:
            self.online.train()
        if self.config.model_type in ("conv", "conv_context"):
            mask = fatal_mask(np.asarray(states), self.config.env.board_size)
            mask[~mask.any(axis=1)] = True
            values = np.where(mask, values, -1e9)
        return values

    @torch.no_grad()
    def act(self, states: np.ndarray, epsilon: float, rng: np.random.Generator) -> np.ndarray:
        """Batched epsilon-greedy action selection."""
        states = np.asarray(states, dtype=np.float32)
        if states.ndim == 1:
            states = states[None]
        q_values = self.q_values(states)
        actions = q_values.argmax(axis=1).astype(np.int64)
        explore = rng.random(len(actions)) < epsilon
        count = int(explore.sum())
        if count:
            if self.config.model_type in ("conv", "conv_context"):
                mask = fatal_mask(states, self.config.env.board_size)
                for i in np.flatnonzero(explore):
                    legal = np.flatnonzero(mask[i])
                    actions[i] = rng.choice(legal) if len(legal) else rng.integers(0, N_ACTIONS)
            else:
                actions[explore] = rng.integers(0, N_ACTIONS, size=count)
        return actions

    def greedy_action(self, state: np.ndarray) -> int:
        return int(self.q_values(np.asarray(state, dtype=np.float32)[None])[0].argmax())

    # ------------------------------------------------------------ learning
    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def learn(self, replay: ReplayBuffer, batch_size: int) -> Dict[str, float]:
        batch = replay.sample(batch_size)
        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_states = torch.as_tensor(batch["next_states"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)

        q_values = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            # Double DQN: online net selects, target net evaluates.
            next_q = self.online(next_states)
            if self.config.model_type in ("conv", "conv_context"):
                mask = fatal_mask(batch["next_states"], self.config.env.board_size)
                mask[~mask.any(axis=1)] = True
                next_q = next_q.masked_fill(~torch.as_tensor(mask, device=self.device), -1e9)
            next_actions = next_q.argmax(dim=1, keepdim=True)
            next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
            bootstrap_discount = self.gamma ** self.n_step
            targets = rewards + bootstrap_discount * (1.0 - dones) * next_values

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_sync_updates == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm),
            "q_mean": float(q_values.mean().item()),
            "target_mean": float(targets.mean().item()),
        }

    # ---------------------------------------------------------- checkpoints
    def state_dict(self) -> Dict:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: Dict) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state.get("target", state["online"]))
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state.get("updates", 0))

    def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """Load only network weights (e.g. a legacy ``snake_best.pt``)."""
        self.online.load_state_dict(weights)
        self.target.load_state_dict(self.online.state_dict())

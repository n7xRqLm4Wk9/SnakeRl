"""Replay buffers.

A uniform replay buffer is the default.  Prioritized replay was evaluated and
is intentionally not enabled: with a compact 25-value observation, dense
food reward and n-step returns, the extra complexity and sampling bias did not
appear justified by the original implementation's failure modes.  A clean
``ReplayBuffer`` API makes it straightforward to add later if measured.

The per-environment n-step accumulator guarantees that a transition never
bootstraps across an episode boundary.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, n_features: int = 25, seed: int = 0, dtype=np.float32):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.n_features = n_features
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, n_features), dtype=dtype)
        self.next_states = np.zeros((capacity, n_features), dtype=dtype)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.index = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, done: bool) -> None:
        i = self.index
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.index = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def add_batch(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                  next_states: np.ndarray, dones: np.ndarray) -> None:
        count = len(actions)
        if count == 0:
            return
        start = self.index
        if count > self.capacity:
            # Keep only the newest `capacity` transitions, exactly as if they
            # had been added one at a time.  Advancing the start index by the
            # discarded prefix preserves the final circular layout.
            discarded = count - self.capacity
            start = (start + discarded) % self.capacity
            states = states[-self.capacity:]
            actions = actions[-self.capacity:]
            rewards = rewards[-self.capacity:]
            next_states = next_states[-self.capacity:]
            dones = dones[-self.capacity:]
            count = self.capacity
        first = min(count, self.capacity - start)
        sl = slice(start, start + first)
        self.states[sl] = states[:first]
        self.next_states[sl] = next_states[:first]
        self.actions[sl] = actions[:first]
        self.rewards[sl] = rewards[:first]
        self.dones[sl] = dones[:first]
        remaining = count - first
        if remaining:
            sl = slice(0, remaining)
            self.states[sl] = states[first:]
            self.next_states[sl] = next_states[first:]
            self.actions[sl] = actions[first:]
            self.rewards[sl] = rewards[first:]
            self.dones[sl] = dones[first:]
        self.index = (start + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty replay buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "dones": self.dones[idx],
        }

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "capacity": np.asarray(self.capacity),
            "index": np.asarray(self.index),
            "size": np.asarray(self.size),
            "states": self.states[:self.size],
            "next_states": self.next_states[:self.size],
            "actions": self.actions[:self.size],
            "rewards": self.rewards[:self.size],
            "dones": self.dones[:self.size],
            "rng_state": np.asarray(self._pack_rng_state(), dtype=object),
        }

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        size = int(state["size"])
        if size > self.capacity:
            raise ValueError(f"checkpoint replay size {size} exceeds capacity {self.capacity}")
        self.index = int(state["index"])
        self.size = size
        self.states[:size] = state["states"]
        self.next_states[:size] = state["next_states"]
        self.actions[:size] = state["actions"]
        self.rewards[:size] = state["rewards"]
        self.dones[:size] = state["dones"]
        rng_state = state.get("rng_state")
        if rng_state is not None:
            self.rng.bit_generator.state = self._unpack_rng_state(rng_state)

    def _pack_rng_state(self) -> Dict:
        return self.rng.bit_generator.state

    @staticmethod
    def _unpack_rng_state(value) -> Dict:
        if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
            return value.item()
        if isinstance(value, dict):
            return value
        return value.item()


class NStepAccumulator:
    """Per-environment n-step return builder.

    For every environment we keep the last n transitions.  When the episode
    ends we emit all pending transitions with ``done=True`` and *no* value
    beyond the terminal transition.  Pending transitions are cleared on reset,
    so no transition can mix rewards from different episodes.
    """

    def __init__(self, num_envs: int, n_step: int, gamma: float):
        if n_step < 1:
            raise ValueError("n_step must be >= 1")
        self.num_envs = num_envs
        self.n_step = n_step
        self.gamma = gamma
        self.buffers: List[Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]]] = [
            deque() for _ in range(num_envs)
        ]

    def reset_env(self, env_index: int) -> None:
        self.buffers[env_index].clear()

    def reset_all(self) -> None:
        for buffer in self.buffers:
            buffer.clear()

    def add(self, env_index: int, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, done: bool) -> List[Tuple]:
        """Add one transition and return any n-step transitions now ready."""
        buffer = self.buffers[env_index]
        buffer.append((state, action, reward, next_state, done))
        ready: List[Tuple] = []
        if done:
            # Emit every suffix, truncating exactly at this terminal transition.
            while buffer:
                ready.append(self._aggregate(buffer))
                buffer.popleft()
        elif len(buffer) >= self.n_step:
            ready.append(self._aggregate(buffer))
            buffer.popleft()
        return ready

    def _aggregate(self, buffer: Deque[Tuple]) -> Tuple:
        state, action = buffer[0][0], buffer[0][1]
        reward_sum = 0.0
        discount = 1.0
        final_next_state = buffer[-1][3]
        final_done = False
        for _, _, reward, next_state, done in buffer:
            reward_sum += discount * reward
            discount *= self.gamma
            final_next_state = next_state
            final_done = done
            if done:
                break
        return state, action, reward_sum, final_next_state, final_done

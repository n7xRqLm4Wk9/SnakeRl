"""Vectorised collection of independent Snake environments.

Environments share one policy and one replay buffer, but each has its own
random generator and its own n-step accumulator.  Simulation is single-process
by design: the environment is allocation-light Python/bitboard code, and on
Colab's single CPU core, multiprocessing adds pickling overhead and usually
reduces throughput.  See README.md for measured throughput.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import EnvConfig
from .env import N_FEATURES, SnakeEnv
from .board_observation import encode_board, observation_size
from .replay import NStepAccumulator, ReplayBuffer


class ParallelSnakeEnv:
    def __init__(self, num_envs: int, env_config: EnvConfig, base_seed: int = 0, model_type: str = "mlp"):
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = num_envs
        self.base_seed = base_seed
        self.model_type = model_type
        self.obs_size = observation_size(env_config.board_size) if model_type in ("conv", "conv_context") else N_FEATURES
        self.envs = [SnakeEnv(env_config, seed=base_seed + i) for i in range(num_envs)]
        self.env_config = env_config
        self.episode_scores = np.zeros(num_envs, dtype=np.int32)
        self.episode_lengths = np.zeros(num_envs, dtype=np.int64)
        self.completed_scores: List[int] = []
        self.completed_lengths: List[int] = []

    def reset(self) -> np.ndarray:
        states = np.empty((self.num_envs, self.obs_size), dtype=np.float32)
        for i, env in enumerate(self.envs):
            obs = env.reset(seed=self.base_seed + i)
            states[i] = encode_board(env) if self.model_type in ("conv", "conv_context") else obs
        self.episode_scores.fill(0)
        self.episode_lengths.fill(0)
        return states

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance every environment once.

        Returns next_states, rewards, dones and the per-env terminal flags.
        For a finished environment ``next_states[i]`` is the *terminal* state
        and the environment is immediately reset into ``reset_states[i]``.
        """
        next_states = np.empty((self.num_envs, self.obs_size), dtype=np.float32)
        reset_states = np.empty_like(next_states)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        for i, env in enumerate(self.envs):
            reward, done = env.step(int(actions[i]))
            rewards[i] = reward
            self.episode_lengths[i] += 1
            if done:
                dones[i] = 1.0
                next_states[i] = encode_board(env) if self.model_type in ("conv", "conv_context") else env.features()
                self.completed_scores.append(env.score)
                self.completed_lengths.append(int(self.episode_lengths[i]))
                self.episode_scores[i] = env.score
                obs = env.reset()
                reset_states[i] = encode_board(env) if self.model_type in ("conv", "conv_context") else obs
                self.episode_lengths[i] = 0
            else:
                next_states[i] = encode_board(env) if self.model_type in ("conv", "conv_context") else env.features()
                reset_states[i] = next_states[i]
        return next_states, rewards, dones, reset_states

    def drain_completed(self) -> Tuple[List[int], List[int]]:
        scores = self.completed_scores
        lengths = self.completed_lengths
        self.completed_scores = []
        self.completed_lengths = []
        return scores, lengths


def potential_from_observation(observation: np.ndarray) -> np.ndarray:
    """Phi(s) = -shortest-path-distance proxy, for a batch of observations.

    The observation stores the shortest food distance of each valid candidate
    cell.  The minimum of these values is a deterministic function of state,
    so it is a state-based potential. Terminal rewards are intentionally not
    shaped, so this implementation is not guaranteed policy-invariant.
    """
    distances = observation[..., 4:18:6]
    valid = observation[..., 0:18:6] < 0.5
    masked = np.where(valid, distances, np.inf)
    best = masked.min(axis=-1)
    fallback = np.where(np.isfinite(best), best, 1.0)
    return -fallback.astype(np.float32)


def shape_rewards(rewards: np.ndarray, states: np.ndarray, next_states: np.ndarray,
                  dones: np.ndarray, gamma: float, scale: float) -> np.ndarray:
    """Apply potential-based shaping to a vector of environment rewards."""
    potential_before = potential_from_observation(states)
    potential_after = potential_from_observation(next_states)
    shaping = gamma * potential_after - potential_before
    # Terminal transitions keep the raw task reward.  This matches the
    # original environment (which returned -1 immediately on collision) and
    # avoids the artifact of a positive "distance" reward on death.
    shaping = np.where(dones > 0.5, 0.0, shaping)
    return (rewards + scale * shaping).astype(np.float32)

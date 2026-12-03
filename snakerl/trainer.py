"""Parallel training loop.

Design notes
------------
* One shared policy acts for all environments in a batched forward pass.
* One shared replay buffer stores n-step transitions from all environments.
* Epsilon and the learning-rate schedule depend on *aggregate environment
  transitions*, which keeps the same number of transitions at different
  environment counts while letting wall-clock efficiency differ.
* Each environment's n-step accumulator is flushed on episode termination, so
  no transition can bootstrap past a terminal state.
* The best checkpoint is selected only by deterministic greedy evaluation on
  fixed seeds, never by training scores.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import deque
from typing import Dict, Optional

import numpy as np
import torch

from .agent import DQNAgent, resolve_device
from .checkpoint import BestRecord, CheckpointManager
from .config import TrainConfig
from .env import N_FEATURES
from .board_observation import observation_size, fatal_mask
from .evaluation import format_summary, run_greedy_episodes
from .replay import NStepAccumulator, ReplayBuffer
from .vecenv import ParallelSnakeEnv, shape_rewards


class Trainer:
    def __init__(
        self,
        config: TrainConfig,
        resume: bool = False,
        checkpoint_dir: Optional[str] = None,
        eval_fn=run_greedy_episodes,
        verbose: bool = True,
        init_weights: Optional[str] = None,
    ):
        self.config = config
        self.verbose = verbose
        if config.torch_threads:
            torch.set_num_threads(int(config.torch_threads))
        self.device = resolve_device(config.device)
        self.rng = np.random.default_rng(config.seed)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        self.agent = DQNAgent(config, self.device)
        size = observation_size(config.env.board_size) if config.model_type in ("conv", "conv_context") else N_FEATURES
        self.replay = ReplayBuffer(config.buffer_capacity, size, seed=config.seed, dtype=np.float16 if config.model_type in ("conv", "conv_context") else np.float32)
        self.nstep = NStepAccumulator(config.num_envs, config.n_step, config.gamma)
        self.envs = ParallelSnakeEnv(config.num_envs, config.env, base_seed=config.seed, model_type=config.model_type)
        self.checkpoints = CheckpointManager(checkpoint_dir or config.checkpoint_dir)
        self.eval_fn = eval_fn
        self.global_env_steps = 0
        self.episodes = 0
        self.resumed = False
        self.update_credit = 0
        if resume and init_weights:
            raise ValueError("resume and init_weights are mutually exclusive")
        if init_weights:
            weights = torch.load(init_weights, map_location="cpu", weights_only=True)
            self.agent.load_weights(weights)
        if resume:
            self.resumed = self._resume()

    # -------------------------------------------------------------- resume
    def _resume(self) -> bool:
        state = self.checkpoints.load_latest()
        if state is None:
            # Fall back to weight-only checkpoints from the v2 notebook.
            legacy = os.path.join(self.checkpoints.directory, "best.pt")
            if os.path.exists(legacy):
                self.agent.load_weights(torch.load(legacy, map_location="cpu", weights_only=True))
                self._log(f"Resumed weights from {legacy}; starting a fresh schedule.")
                return True
            self._log("No checkpoint found; starting from scratch.")
            return False
        saved_config = state.get("config", {})
        saved_type = saved_config.get("model_type", "mlp")
        saved_board = saved_config.get("env", {}).get("board_size", 10)
        if saved_type != self.config.model_type or saved_board != self.config.env.board_size:
            raise ValueError(f"Checkpoint model/board ({saved_type}, {saved_board}) does not match requested ({self.config.model_type}, {self.config.env.board_size})")
        self.agent.load_state_dict(state["model"])
        self.global_env_steps = int(state.get("global_env_steps", 0))
        self.episodes = int(state.get("episodes", 0))
        self.update_credit = int(state.get("extra", {}).get("update_credit", 0))
        self.rng = self.checkpoints.restore_rng(state)
        if self.config.save_replay:
            restored = self.checkpoints.load_replay(self.replay)
            self._log(f"Replay buffer restored: {restored} ({len(self.replay):,} transitions)")
        self._log(
            f"Resumed {self.checkpoints.latest_path} at "
            f"{self.global_env_steps:,} env steps / {self.episodes:,} episodes"
        )
        return True

    # ------------------------------------------------------------- logging
    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def epsilon(self) -> float:
        if self.config.epsilon_override is not None:
            return float(self.config.epsilon_override)
        cfg = self.config
        fraction = min(1.0, self.global_env_steps / max(1, cfg.eps_decay_steps))
        return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * fraction

    # --------------------------------------------------------------- train
    def train(self) -> Dict:
        cfg = self.config
        if cfg.train_every_transitions < 1:
            raise ValueError("train_every_transitions must be positive")
        start_time = time.time()
        last_log = start_time
        last_save = start_time
        last_replay_save = start_time
        last_eval = start_time
        last_eval_steps = self.global_env_steps
        recent_scores = deque(maxlen=1000)
        recent_lengths = deque(maxlen=1000)
        losses = deque(maxlen=200)
        stop_reason = "step budget reached"

        states = self.envs.reset()
        self.nstep.reset_all()
        # New environment transitions accumulate in `update_credit`; every
        # train_every_transitions env transitions produces one gradient update.
        # This is exact even when train_every is not a multiple of num_envs.
        ready_to_train = len(self.replay) >= max(cfg.batch_size, cfg.warmup_transitions)
        self._log(
            f"Training on {self.device} | {cfg.num_envs} envs | "
            f"target {cfg.total_env_steps:,} env steps | "
            f"batch {cfg.batch_size} | n-step {cfg.n_step} | "
            f"gamma {cfg.gamma} | reward {cfg.env.reward_mode}"
        )
        if self.resumed:
            self._log(f"Current epsilon: {self.epsilon():.3f} | LR: {self.agent.learning_rate():.2e}")

        try:
            while self.global_env_steps < cfg.total_env_steps:
                elapsed = time.time() - start_time
                if cfg.max_minutes is not None and elapsed >= cfg.max_minutes * 60:
                    stop_reason = "time limit reached"
                    break
                progress = cfg.progress(self.global_env_steps, elapsed)
                lr = cfg.lr * max(cfg.min_lr_fraction, 1.0 - progress)
                self.agent.set_learning_rate(lr)
                epsilon = self.epsilon()

                actions = self.agent.act(states, epsilon, self.rng)
                next_states, rewards, dones, reset_states = self.envs.step(actions)
                self.global_env_steps += cfg.num_envs
                completed_scores, completed_lengths = self.envs.drain_completed()
                if completed_scores:
                    recent_scores.extend(completed_scores)
                    recent_lengths.extend(completed_lengths)
                    self.episodes += len(completed_scores)

                if cfg.env.reward_mode == "potential":
                    if cfg.model_type == "mlp":
                        rewards = shape_rewards(rewards, states, next_states, dones,
                                                cfg.env.shaping_gamma, cfg.env.shaping_scale)
                    else:
                        def potential(batch):
                            n=cfg.env.board_size; side=2*n+1
                            grid=batch[:,:9*side*side].reshape(-1,9,side,side)
                            distances=np.stack((grid[:,7,n-1,n], grid[:,7,n,n+1], grid[:,7,n,n-1]),axis=1)
                            legal=fatal_mask(batch,n)
                            return -np.min(np.where(legal,distances,1.0),axis=1)
                        delta=cfg.env.shaping_gamma*potential(next_states)-potential(states)
                        rewards = rewards + cfg.env.shaping_scale*np.where(dones,0,delta)

                for i in range(cfg.num_envs):
                    ready = self.nstep.add(
                        i, states[i], int(actions[i]), float(rewards[i]),
                        next_states[i], bool(dones[i]),
                    )
                    for transition in ready:
                        self.replay.add(*transition)
                states = reset_states

                if not ready_to_train:
                    ready_to_train = len(self.replay) >= max(cfg.batch_size, cfg.warmup_transitions)
                if ready_to_train:
                    self.update_credit += cfg.num_envs
                    updates, self.update_credit = divmod(self.update_credit, cfg.train_every_transitions)
                    if updates:
                        for _ in range(updates):
                            losses.append(self.agent.learn(self.replay, cfg.batch_size)["loss"])

                now = time.time()
                if now - last_log >= cfg.log_every_seconds:
                    self._log_progress(
                        elapsed, recent_scores, recent_lengths, losses, epsilon, lr
                    )
                    last_log = now

                if now - last_save >= cfg.save_every_seconds:
                    save_replay = (
                        cfg.save_replay
                        and now - last_replay_save >= cfg.replay_save_every_seconds
                    )
                    self._save_latest(save_replay=save_replay)
                    last_save = now
                    if save_replay:
                        last_replay_save = now

                if self.global_env_steps - last_eval_steps >= cfg.eval_every_env_steps:
                    self._evaluate_and_maybe_save()
                    last_eval_steps = self.global_env_steps
                    last_eval = now
        except KeyboardInterrupt:
            stop_reason = "interrupted"
            self._log("\nInterrupted; saving latest checkpoint...")

        self._save_latest()
        result = self._evaluate_and_maybe_save()
        self._log(
            f"Training finished ({stop_reason}) | env steps {self.global_env_steps:,} | "
            f"episodes {self.episodes:,} | elapsed {(time.time() - start_time) / 60:.1f} min"
        )
        return result

    # ------------------------------------------------------------- helpers
    def _log_progress(self, elapsed, scores, lengths, losses, epsilon, lr) -> None:
        avg = float(np.mean(scores)) if scores else 0.0
        med = float(np.median(scores)) if scores else 0.0
        best = int(max(scores)) if scores else 0
        surv = float(np.mean(lengths)) if lengths else 0.0
        loss = float(np.mean(losses)) if losses else 0.0
        steps_per_sec = self.global_env_steps / max(1e-9, elapsed)
        self._log(
            f"steps {self.global_env_steps:>10,} | episodes {self.episodes:>8,} | "
            f"eps {epsilon:.3f} | lr {lr:.1e} | avg1000 {avg:6.2f} | med {med:5.1f} | "
            f"best {best:3d} | surv {surv:6.1f} | loss {loss:.4f} | "
            f"{steps_per_sec:,.0f} env-steps/s"
        )

    def _save_latest(self, save_replay: Optional[bool] = None) -> None:
        if save_replay is None:
            save_replay = self.config.save_replay
        self.checkpoints.save_latest(
            self.agent,
            global_env_steps=self.global_env_steps,
            episodes=self.episodes,
            config=self.config.to_dict(),
            rng=self.rng,
            replay=self.replay if save_replay else None,
            extra={"resumed": self.resumed, "update_credit": self.update_credit},
        )

    def _evaluate_and_maybe_save(self) -> Dict:
        result = self.eval_fn(
            self.agent,
            self.config.env,
            games=self.config.eval_games,
            seed_base=self.config.eval_seed_base,
            batch_size=min(256, max(1, self.config.eval_games)),
        )
        improved = result["mean_score"] > self.checkpoints.best.mean_score
        record = BestRecord(
            mean_score=result["mean_score"],
            median_score=result["median_score"],
            max_score=result["max_score"],
            games=result["games"],
            global_env_steps=self.global_env_steps,
            episodes=self.episodes,
            seed_base=self.config.eval_seed_base,
            timestamp=time.time(),
        )
        promoted = self.checkpoints.save_best(self.agent, record)
        self._log(
            ("NEW BEST " if promoted else "eval ") + format_summary(result)
            + (" (not promoted)" if not promoted and not improved else "")
        )
        return result

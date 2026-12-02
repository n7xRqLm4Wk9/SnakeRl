#!/usr/bin/env python3
"""Benchmark environment and training throughput.

Usage:
    python scripts/benchmark.py --env-counts 64 128 256 512 --train-steps 200000
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from snakerl.agent import DQNAgent
from snakerl.config import EnvConfig, TrainConfig
from snakerl.trainer import Trainer
from snakerl.vecenv import ParallelSnakeEnv, shape_rewards


def benchmark_env_counts(counts, steps=200, hidden=128):
    torch.set_num_threads(2)
    results = []
    for count in counts:
        cfg = TrainConfig(num_envs=count, hidden_size=hidden,
                          env=EnvConfig(reward_mode="potential"), torch_threads=2)
        agent = DQNAgent(cfg)
        envs = ParallelSnakeEnv(count, cfg.env, base_seed=0)
        states = envs.reset()
        rng = np.random.default_rng(0)
        start = time.time()
        for _ in range(steps):
            actions = agent.act(states, 0.1, rng)
            next_states, rewards, dones, reset_states = envs.step(actions)
            rewards = shape_rewards(rewards, states, next_states, dones, 0.99, 1.0)
            states = reset_states
        elapsed = time.time() - start
        results.append({
            "num_envs": count,
            "env_steps_per_second": steps * count / elapsed,
            "ms_per_vector_step": elapsed / steps * 1000,
        })
        print(f"env={count:4d} | {results[-1]['env_steps_per_second']:10,.0f} env-steps/s "
              f"| {results[-1]['ms_per_vector_step']:7.2f} ms/vector-step", flush=True)
    return results


def benchmark_training(counts, total_steps=200_000):
    results = []
    for count in counts:
        directory = f"/tmp/snakerl_bench_{count}"
        shutil.rmtree(directory, ignore_errors=True)
        cfg = TrainConfig(
            num_envs=count, total_env_steps=total_steps, batch_size=256,
            buffer_capacity=100_000, warmup_transitions=5_000,
            train_every_transitions=128, hidden_size=128,
            eval_every_env_steps=10_000_000, eval_games=10,
            log_every_seconds=10_000, save_every_seconds=10_000,
            checkpoint_dir=directory, torch_threads=2,
            env=EnvConfig(reward_mode="potential"), seed=0,
        )
        start = time.time()
        trainer = Trainer(cfg, verbose=False)
        result = trainer.train()
        elapsed = time.time() - start
        results.append({
            "num_envs": count,
            "env_steps_per_second": trainer.global_env_steps / elapsed,
            "seconds": elapsed,
            "updates": trainer.agent.updates,
            "eval_mean_score": result["mean_score"],
        })
        print(f"train envs={count:4d} | {results[-1]['env_steps_per_second']:10,.0f} env-steps/s "
              f"| {elapsed:6.2f}s | updates {trainer.agent.updates:,} "
              f"| eval {result['mean_score']:.2f}", flush=True)
        shutil.rmtree(directory, ignore_errors=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-counts", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--env-steps", type=int, default=200)
    parser.add_argument("--train-steps", type=int, default=200_000)
    parser.add_argument("--output", default="benchmarks/throughput.json")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
        "env_benchmark": benchmark_env_counts(args.env_counts, args.env_steps),
        "training_benchmark": benchmark_training(args.env_counts, args.train_steps),
    }
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print("saved", args.output)


if __name__ == "__main__":
    main()

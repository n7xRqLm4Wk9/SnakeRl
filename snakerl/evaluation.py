"""Deterministic greedy evaluation, independent from training environments."""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import EnvConfig, EvalConfig
from .env import SnakeEnv
from .board_observation import encode_board


def run_greedy_episodes(agent, env_config: EnvConfig, games: int, seed_base: int,
                        batch_size: int = 256) -> Dict:
    """Evaluate the current online network with epsilon = 0.

    A fixed list of seeds makes evaluations comparable across model versions.
    The caller's training state is preserved.
    """
    if games < 1:
        raise ValueError("games must be >= 1")
    was_training = agent.online.training
    agent.online.eval()
    scores = np.zeros(games, dtype=np.int64)
    lengths = np.zeros(games, dtype=np.int64)
    food = np.zeros(games, dtype=np.int64)
    start = time.time()

    # Run in fixed-seed batches so the evaluator is deterministic and memory
    # use is independent of the number of games.
    completed = 0
    while completed < games:
        count = min(batch_size, games - completed)
        seeds = [seed_base + completed + i for i in range(count)]
        envs = [SnakeEnv(env_config, seed=seed) for seed in seeds]
        initial = [env.reset(seed=seed) for env, seed in zip(envs, seeds)]
        states = np.stack([encode_board(env) for env in envs] if agent.config.model_type in ("conv", "conv_context") else initial)
        active = np.ones(count, dtype=bool)
        local_lengths = np.zeros(count, dtype=np.int64)
        while active.any():
            q_values = agent.q_values(states)
            actions = q_values.argmax(axis=1)
            for i, env in enumerate(envs):
                if not active[i]:
                    continue
                _, done = env.step(int(actions[i]))
                local_lengths[i] += 1
                if done:
                    active[i] = False
                    scores[completed + i] = env.score
                    lengths[completed + i] = local_lengths[i]
                    food[completed + i] = env.score
                else:
                    states[i] = encode_board(env) if agent.config.model_type in ("conv", "conv_context") else env.features()
        completed += count

    if was_training:
        agent.online.train()
    return {
        "games": int(games),
        "completion_rate": float((scores == env_config.board_size**2 - 3).mean()),
        "p10_score": float(np.percentile(scores,10)),
        "games_under_50": int((scores < 50).sum()),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "max_score": int(scores.max()),
        "min_score": int(scores.min()),
        "std_score": float(scores.std()),
        "mean_survival_steps": float(lengths.mean()),
        "median_survival_steps": float(np.median(lengths)),
        "mean_food_per_game": float(food.mean()),
        "total_food": int(food.sum()),
        "seed_base": int(seed_base),
        "duration_seconds": time.time() - start,
        "scores": scores,
        "lengths": lengths,
    }


def summary_dict(result: Dict, include_scores: bool = True) -> Dict:
    summary = {key: value for key, value in result.items()
               if key not in ("scores", "lengths")}
    if include_scores:
        summary["scores"] = result["scores"].tolist()
        summary["survival_steps"] = result["lengths"].tolist()
    return summary


def save_results(result: Dict, output_dir: str, label: str) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    json_path = os.path.join(output_dir, f"{safe_label}.json")
    csv_path = os.path.join(output_dir, f"{safe_label}.csv")
    with open(json_path, "w") as handle:
        json.dump(summary_dict(result), handle, indent=2)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["game", "seed", "score", "survival_steps", "food_collected"])
        for i, (score, length) in enumerate(zip(result["scores"], result["lengths"])):
            writer.writerow([i, result["seed_base"] + i, int(score), int(length), int(score)])
    return {"json": json_path, "csv": csv_path}


def format_summary(result: Dict) -> str:
    return (
        "games {games} | mean {mean_score:.2f} | median {median_score:.1f} | "
        "max {max_score} | min {min_score} | std {std_score:.2f} | "
        "survival {mean_survival_steps:.1f} | food {mean_food_per_game:.2f}"
    ).format(**result)

"""Checkpoint management for interruptible Colab training.

Three files are maintained independently:

* ``latest.pt``   - full training state, written periodically and on exit.
* ``best.pt``     - network weights of the best *evaluated* model.
* ``best.json``   - small metadata file describing the best evaluation.

A checkpoint is only promoted to "best" when the deterministic evaluation
score improves, so a later, worse model can never overwrite a better one.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from .replay import ReplayBuffer


@dataclass
class BestRecord:
    mean_score: float = -float("inf")
    median_score: float = -float("inf")
    max_score: int = -1
    games: int = 0
    global_env_steps: int = 0
    episodes: int = 0
    seed_base: int = 0
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, data: Dict) -> "BestRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class CheckpointManager:
    def __init__(self, directory: str):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.latest_path = os.path.join(directory, "latest.pt")
        self.best_path = os.path.join(directory, "best.pt")
        self.best_meta_path = os.path.join(directory, "best.json")
        self.replay_path = os.path.join(directory, "replay.npz")
        self.best = self._load_best_record()

    # ---------------------------------------------------------------- best
    def _load_best_record(self) -> BestRecord:
        if not os.path.exists(self.best_meta_path):
            return BestRecord()
        try:
            with open(self.best_meta_path) as handle:
                return BestRecord.from_dict(json.load(handle))
        except Exception as exc:  # pragma: no cover - corrupt metadata
            print(f"Warning: could not read {self.best_meta_path}: {exc}")
            return BestRecord()

    def save_best(self, agent, record: BestRecord) -> bool:
        """Save weights only if they improve on the stored best record."""
        if record.mean_score <= self.best.mean_score:
            return False
        tmp = self.best_path + ".tmp"
        torch.save(agent.online.state_dict(), tmp)
        os.replace(tmp, self.best_path)
        self.best = record
        tmp = self.best_meta_path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(record.to_dict(), handle, indent=2)
        os.replace(tmp, self.best_meta_path)
        return True

    # -------------------------------------------------------------- latest
    def save_latest(self, agent, global_env_steps: int, episodes: int,
                    config: Dict, rng: np.random.Generator,
                    replay: Optional[ReplayBuffer] = None,
                    replay_path: Optional[str] = None,
                    extra: Optional[Dict] = None) -> None:
        state = {
            "model": agent.state_dict(),
            "global_env_steps": int(global_env_steps),
            "episodes": int(episodes),
            "config": config,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "action_rng": rng.bit_generator.state,
            "extra": extra or {},
            "format_version": 2,
        }
        tmp = self.latest_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.latest_path)
        if replay is not None:
            target = replay_path or self.replay_path
            tmp = target + ".tmp.npz"
            np.savez_compressed(tmp, **replay.state_dict())
            os.replace(tmp, target)

    def load_latest(self) -> Optional[Dict]:
        if not os.path.exists(self.latest_path):
            return None
        return torch.load(self.latest_path, map_location="cpu", weights_only=False)

    def load_replay(self, replay: ReplayBuffer, path: Optional[str] = None) -> bool:
        target = path or self.replay_path
        if not os.path.exists(target):
            return False
        try:
            with np.load(target, allow_pickle=True) as data:
                replay.load_state_dict({key: data[key] for key in data.files})
            return True
        except Exception as exc:
            print(f"Warning: could not restore replay buffer: {exc}")
            return False

    def restore_rng(self, state: Dict) -> np.random.Generator:
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        rng = np.random.default_rng()
        if "action_rng" in state:
            rng.bit_generator.state = state["action_rng"]
        return rng

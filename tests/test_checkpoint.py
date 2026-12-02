import json
import os

import numpy as np
import torch

from snakerl.agent import DQNAgent
from snakerl.checkpoint import BestRecord, CheckpointManager
from snakerl.config import TrainConfig
from snakerl.replay import ReplayBuffer


def test_best_checkpoint_never_overwritten_by_worse(tmp_path):
    cfg = TrainConfig(device="cpu", torch_threads=1, hidden_size=16)
    agent = DQNAgent(cfg)
    manager = CheckpointManager(str(tmp_path))
    good = BestRecord(mean_score=20.0, median_score=20.0, max_score=30, games=100)
    worse = BestRecord(mean_score=5.0, median_score=4.0, max_score=10, games=100)
    assert manager.save_best(agent, good)
    first_bytes = open(manager.best_path, "rb").read()
    assert not manager.save_best(agent, worse)
    assert open(manager.best_path, "rb").read() == first_bytes
    assert manager.best.mean_score == 20.0
    with open(manager.best_meta_path) as handle:
        assert json.load(handle)["mean_score"] == 20.0


def test_latest_checkpoint_full_resume(tmp_path):
    cfg = TrainConfig(device="cpu", torch_threads=1, hidden_size=16, buffer_capacity=50)
    agent = DQNAgent(cfg)
    replay = ReplayBuffer(50, 25, seed=0)
    rng = np.random.default_rng(3)
    for i in range(20):
        replay.add(np.full(25, i), i % 3, i, np.full(25, i + 1), False)
    manager = CheckpointManager(str(tmp_path))
    manager.save_latest(agent, 1234, 56, cfg.to_dict(), rng, replay=replay)
    assert os.path.exists(manager.latest_path)
    assert os.path.exists(manager.replay_path)

    restored = DQNAgent(cfg)
    state = manager.load_latest()
    restored.load_state_dict(state["model"])
    assert state["global_env_steps"] == 1234
    assert state["episodes"] == 56
    for a, b in zip(agent.online.parameters(), restored.online.parameters()):
        assert torch.equal(a, b)
    replay2 = ReplayBuffer(50, 25)
    assert manager.load_replay(replay2)
    assert np.array_equal(replay.states, replay2.states)
    assert np.array_equal(replay.actions, replay2.actions)
    restored_rng = manager.restore_rng(state)
    assert np.array_equal(rng.random(5), restored_rng.random(5))


def test_missing_checkpoint_returns_none(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    assert manager.load_latest() is None
    replay = ReplayBuffer(10, 25)
    assert not manager.load_replay(replay)

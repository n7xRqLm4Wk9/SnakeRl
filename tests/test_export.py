import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "android"))
from snake_runner import Runner, SnakeGame, make_features, play  # noqa: E402

from snakerl.agent import DQNAgent  # noqa: E402
from snakerl.config import TrainConfig  # noqa: E402
from snakerl.env import SnakeEnv, evaluate_board_consistency  # noqa: E402
from snakerl.export import export_model  # noqa: E402


def test_json_export_matches_torch_predictions(tmp_path):
    cfg = TrainConfig(device="cpu", torch_threads=1, hidden_size=16)
    agent = DQNAgent(cfg)
    # Random but deterministic weights.
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    paths = export_model(agent, str(tmp_path), prefix="snake_best")
    assert os.path.exists(paths["weights"])
    assert os.path.exists(paths["config"])
    runner = Runner.from_json(paths["weights"])
    env = SnakeEnv(seed=0)
    obs = env.reset()
    for _ in range(300):
        torch_q = agent.q_values(obs[None])[0]
        python_q = np.asarray(runner.q_values(obs))
        assert np.allclose(torch_q, python_q, atol=1e-5), (torch_q, python_q)
        action = int(np.argmax(torch_q))
        _, done = env.step(action)
        obs = env.features()
        if done:
            break
    with open(paths["config"]) as handle:
        config = json.load(handle)
    assert config["observation"]["size"] == 25
    assert config["network"]["input_size"] == 25


def test_python_features_match_training_features():
    env = SnakeEnv(seed=5)
    env.reset()
    for _ in range(200):
        expected = env.features()
        actual = np.asarray(
            make_features(env.n, list(env.body), env.dir, env.food),
            dtype=np.float32,
        )
        assert np.allclose(expected, actual, atol=1e-6)
        _, done = env.step(env.rng.randrange(3))
        if done:
            break


def test_android_runner_plays_complete_game():
    runner = Runner({"f1.weight": [[0.0] * 25 for _ in range(4)],
                     "f1.bias": [0.0] * 4,
                     "f2.weight": [[0.0] * 4 for _ in range(4)],
                     "f2.bias": [0.0] * 4,
                     "f3.weight": [[0.0, 0.0, 0.0, 0.0] for _ in range(3)],
                     "f3.bias": [0.0, 1.0, 0.0]})
    # Always turns right; must eventually die, but never crash.
    score = play(runner, n=10, seed=0, max_steps=500)
    assert score >= 0

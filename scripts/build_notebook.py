"""Build SnakeRL_v2_Parallel.ipynb from a small declarative spec."""
import json

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})

def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})

md("""
# SnakeRL — Parallel Double DQN that learns to play Snake consistently

This notebook is a thin front-end for the modular `snakerl` package.  It:

1. installs dependencies (PyTorch is preinstalled on Colab),
2. runs the environment and agent test-suite,
3. trains with many independent environments sharing one policy/replay buffer,
4. evaluates the greedy policy on fixed seeds (500+ games),
5. exports a PyTorch checkpoint, a lightweight JSON weight file and a config
   file for the Pydroid 3 runner.

**Runtime → Run all.**  Training is resumable: if Colab disconnects, rerun the
cells with `RESUME = True`.

The implementation and measured design choices are documented in `README.md`.
""")

md("""
## 1. Setup

On Colab, PyTorch is already installed.  The cell below only installs NumPy
when it is missing, and adds the repository to `sys.path`.
""")

code("""
import importlib.util, os, sys

if importlib.util.find_spec("numpy") is None:
    !pip -q install numpy
if importlib.util.find_spec("pytest") is None:
    !pip -q install pytest
if importlib.util.find_spec("torch") is None:
    !pip -q install torch

# When opened from the GitHub repository, the package is next to the notebook.
REPO_DIR = os.getcwd()
if not os.path.exists(os.path.join(REPO_DIR, "snakerl")):
    # Adjust if you cloned the repository elsewhere.
    REPO_DIR = "/content/SnakeRl"
    if not os.path.exists(REPO_DIR):
        # Publish the project branch first, or upload the repository to Colab.
        !git clone --branch arena/93e43c47-snakerl https://github.com/n7xRqLm4Wk9/SnakeRl.git /content/SnakeRl
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import torch
from snakerl.config import EnvConfig, TrainConfig
from snakerl.agent import resolve_device
from snakerl.trainer import Trainer
from snakerl.evaluation import run_greedy_episodes, save_results, format_summary
from snakerl.export import export_model

DEVICE = resolve_device("auto")
print("torch", torch.__version__, "| device", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
""")

md("""
## 2. Configuration

`TOTAL_ENV_STEPS` counts transitions from all environments.  `MAX_MINUTES` is
an optional wall-clock guard for Colab sessions.  The defaults come from
measured ablations (see README), not from the original notebook.
""")

code("""
# ------------------------- user configuration -------------------------
RESUME = False              # True after a Colab disconnect
NUM_ENVS = 128              # try 64/128/256/512 after benchmarking
TOTAL_ENV_STEPS = 10_000_000
MAX_MINUTES = None          # e.g. 45 to stop after 45 minutes
SEED = 0
BOARD_SIZE = 10
CHECKPOINT_DIR = "checkpoints"
EVAL_GAMES = 500            # fixed-seed greedy evaluation
SAVE_REPLAY = True          # set False to reduce checkpoint size
# ----------------------------------------------------------------------

env_cfg = EnvConfig(board_size=BOARD_SIZE, reward_mode="potential", seed=SEED)
train_cfg = TrainConfig(
    num_envs=NUM_ENVS,
    total_env_steps=TOTAL_ENV_STEPS,
    max_minutes=MAX_MINUTES,
    seed=SEED,
    env=env_cfg,
    checkpoint_dir=CHECKPOINT_DIR,
    save_replay=SAVE_REPLAY,
    eval_games=EVAL_GAMES,
    eval_every_env_steps=1_000_000,
    log_every_seconds=15,
)
print(train_cfg)
""")

md("""
## 3. Test the environment and agent before training

The tests verify collision rules, food spawning, state dimensions, replay
wrap-around, terminal n-step handling, batched inference, checkpoint resume,
JSON export and exact PyTorch/pure-Python prediction agreement.
""")

code("""
import subprocess, sys
result = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                        cwd=REPO_DIR, capture_output=True, text=True)
print(result.stdout[-4000:])
print(result.stderr[-2000:])
if result.returncode != 0:
    raise RuntimeError("Tests failed; do not start training.")
""")

md("""
## 4. Train

The loop uses batched inference, one shared replay buffer and per-environment
n-step accumulators.  `latest.pt` is written periodically; `best.pt` is only
replaced when fixed-seed greedy evaluation improves.
""")

code("""
trainer = Trainer(train_cfg, resume=RESUME)
final_eval = trainer.train()
print(format_summary(final_eval))
""")

md("""
## 5. Evaluate the best checkpoint on 500+ fixed-seed games

Evaluation uses the greedy policy with no exploration.  The same seed list is
used for every model version, so comparisons are paired and fair.  Results are
saved as JSON and CSV.
""")

code("""
from snakerl.agent import DQNAgent

best = DQNAgent(train_cfg)
state = __import__("torch").load(
    os.path.join(CHECKPOINT_DIR, "best.pt"), map_location="cpu", weights_only=True)
best.load_weights(state)
result = run_greedy_episodes(
    best, env_cfg, games=max(EVAL_GAMES, 500), seed_base=train_cfg.eval_seed_base)
paths = save_results(result, "eval_results", "best_model")
print(format_summary(result))
print("saved:", paths)
""")

md("""
## 6. Watch the trained snake
""")

code("""
import numpy as np
from PIL import Image
from IPython.display import Image as IPImage, display
from snakerl.env import SnakeEnv

def frame(env, scale=14):
    n = env.n
    grid = np.zeros((n, n, 3), np.uint8)
    grid[:] = (22, 26, 16)
    for cell in env.body:
        grid[cell // n, cell % n] = (120, 170, 70)
    head = env.body[0]
    grid[head // n, head % n] = (210, 240, 130)
    if env.food >= 0:
        grid[env.food // n, env.food % n] = (230, 80, 70)
    return np.kron(grid, np.ones((scale, scale, 1), np.uint8))

env = SnakeEnv(env_cfg, seed=123)
best_score, best_frames = -1, None
for _ in range(10):
    obs = env.reset()
    frames = [frame(env)]
    done = False
    while not done:
        action = int(best.q_values(obs[None]).argmax(axis=1)[0])
        _, done = env.step(action)
        obs = env.features()
        frames.append(frame(env))
    if env.score > best_score:
        best_score, best_frames = env.score, frames
if len(best_frames) > 1200:
    best_frames = best_frames[::len(best_frames) // 1200 + 1]
imgs = [Image.fromarray(f) for f in best_frames]
imgs[0].save("snake.gif", save_all=True, append_images=imgs[1:], duration=60, loop=0)
print("Best of 10 games: score", best_score)
display(IPImage("snake.gif"))
""")

md("""
## 7. Export for Android (Pydroid 3, no PyTorch/NumPy required)

The JSON file keeps the original parameter names (`f1.weight`, ...).  The
config file documents the observation format.  The export cell verifies that
the pure-Python runner produces identical Q-values and actions.
""")

code("""
paths = export_model(best, "export", board_size=BOARD_SIZE, prefix="snake_best")
print(paths)

import sys
sys.path.insert(0, os.path.join(REPO_DIR, "android"))
from snake_runner import Runner, make_features
from snakerl.env import SnakeEnv

runner = Runner.from_json(paths["weights"])
env = SnakeEnv(env_cfg, seed=7)
obs = env.reset()
max_diff = 0.0
for _ in range(500):
    torch_q = best.q_values(obs[None])[0]
    python_q = runner.q_values(obs)
    max_diff = max(max_diff, max(abs(float(a) - b) for a, b in zip(torch_q, python_q)))
    assert int(torch_q.argmax()) == runner.act(obs)
    _, done = env.step(int(torch_q.argmax()))
    obs = env.features()
    if done:
        break
print("max |PyTorch - pure Python| Q-value difference:", max_diff)
assert max_diff < 1e-4
""")

md("""
## 8. Download / persist artifacts
""")

code("""
try:
    from google.colab import files
    for path in (paths["weights"], paths["config"], paths["checkpoint"]):
        files.download(path)
except Exception as exc:
    print("Not running in Colab or download unavailable:", exc)

# Optional: copy checkpoints to Google Drive
# from google.colab import drive
# drive.mount('/content/drive')
# import shutil
# for name in ('best.pt', 'latest.pt', 'best.json'):
#     src = os.path.join(CHECKPOINT_DIR, name)
#     if os.path.exists(src):
#         shutil.copy2(src, '/content/drive/MyDrive/' + name)
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": "SnakeRL_v2_Parallel.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
with open("SnakeRL_v2_Parallel.ipynb", "w") as handle:
    json.dump(notebook, handle, indent=1)
print("wrote notebook with", len(cells), "cells")

# SnakeRL

A modular Snake environment, shared-replay parallel Double DQN trainer, fixed-seed evaluator, and pure-Python Android inference runner. The default network retains the original notebook's `f1`, `f2`, `f3` tensor names and 25→128→128→3 ReLU architecture. The 25 features summarize local collision, reachable space, tail connectivity and food paths; they are lossy, not a complete board encoding. An agent therefore cannot necessarily infer all future traps from them.

## Measured result and limitations

The included `artifacts/snake_final.pt` and `snake_final.json` are **the final weights from training seed 2** of a 3-million-transition experiment, selected after comparing three training seeds on the tuning games. On **1,000 separate, fixed holdout seeds** (20,000,000–20,000,999), greedy evaluation produced:

| games | mean food / score | median | min | max | std dev | mean survival steps |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 80.271 | 85 | 20 | 97 | 15.905 | 1,596.813 |

The score equals food collected (initial length 3 on a 10×10 board; maximum 97). Results and per-game seeds are in `experiments/final_holdout.{json,csv}`. The low minimum and standard deviation show that consistency is not guaranteed, even for this selected run. No confidence about other boards or distributions is implied.

The three training seeds for this configuration scored **66.809, 76.842, 79.544** on 1,000 tuning games each (mean 74.398; across-training-seed std 5.479); see `experiments/ablate_train128*.json`. Selection used those tuning results, so the 80.271 is a holdout score for one selected model, not an estimate of the average training run. Earlier ablations were conducted before a bug fix: all parallel environments initially used the same base environment seed regardless of training seed. The agent/action RNG and network initialization differed, but this matters for reproducing the exact experiments. They also used the old update scheduler, which happened to perform exactly one update per 128 transitions in this particular configuration. Current code fixes both issues; **the supplied artifact is not claimed to be exactly reproducible by the current trainer**, and the current defaults have not been revalidated with an equally long multi-seed experiment.

Comparisons on fixed 1,000-game sets at 3M transitions included 3-step vs 1-step returns (37.322 vs 33.082 mean) and a target-sync / exploration schedule sweep. Dueling improved one older comparison modestly (38.742 vs 37.322), but changes the head and Android format, so it remains optional and is not exportable to Android. Prioritized replay was not added without a measured benefit; uniform replay is simpler. Gradient clipping and a linear learning-rate schedule improve stability/control, but no isolated claim is made for their contribution. Results of other ablations and reward-mode comparisons are in `experiments/`. They are experiment-specific, not universal rankings. The potential-inspired shaping keeps terminal rewards unshaped; **it is not guaranteed policy-invariant**, and the shaping discount must be considered when changing gamma. A random policy averaged 0.16 and a safe-greedy heuristic 25.695 on 200 games in the earlier baseline experiment; these are separate small baseline measurements.

## Throughput

Measured on this sandbox's CPU, PyTorch `2.15.0+cu132`, 2 torch threads, 200k aggregate training transitions, default 128-transition update interval and 10 final evaluation games. Timing includes evaluation, initialization and final checkpoint saving, not just learning. Short, uncontrolled single-run measurements; rerun on the target Colab hardware. Environment-only figures include batched policy inference and reward shaping, not just game physics.

| environments | collection env-steps/s | full trainer env-steps/s |
|---:|---:|---:|
| 64 | 40,243 | 26,101 |
| 128 | 56,432 | 25,770 |
| 256 | 59,300 | 25,967 |
| 512 | 58,706 | 24,962 |

More environments did not monotonically improve throughput. The loop is a single-process collection of independent Python environments with bitboard geometry, batched network inference and shared replay; it is not a fully vectorized simulation. Multiprocessing was not benchmarked in a controlled comparison here, so this is a practical baseline rather than a proven optimum. Benchmark JSON: `benchmarks/throughput_final.json`. Re-run with `python scripts/benchmark.py`.

## Setup and quick start

Python 3.10+ recommended. Only NumPy, PyTorch and pytest are needed for training and tests. On Colab PyTorch is generally preinstalled; GPU is detected automatically, otherwise CPU is used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
python -m snakerl train --num-envs 128 --total-steps 3000000 --checkpoint-dir checkpoints
python -m snakerl evaluate checkpoints/best.pt --games 1000 --seed-base 20000000 --output-dir eval_results
python -m snakerl export checkpoints/best.pt --output-dir export
```

Use `python -m snakerl train --help` for environment count, steps, duration, rewards, replay, architecture and other settings. `--max-minutes` provides a wall-time limit. `--device cpu` forces CPU. Step counts are aggregate transitions, so a run may overshoot its requested budget by up to `num_envs - 1`. Relative actions: 0 straight, 1 right, 2 left. Evaluation is greedy, uses independent games, and writes both summary JSON and per-game CSV. The fixed seeds support paired comparisons; use an untouched seed range for final reporting.

The full pipeline was smoke-tested at 20,000 transitions, then resumed to 25,008 with replay restoration and exported; smoke scores are **not** evidence of learning. The full test suite currently has 35 passing tests.

## Colab

Place a zip of this complete project at `MyDrive/SnakeRL/project.zip` before opening `SnakeRL_v2_Parallel.ipynb` and selecting Run All. Drive authorization can require a Google prompt, especially the first time; Colab does not provide a guaranteed prompt-free mount. The notebook extracts the zip, runs tests, auto-resumes each model/seed from its own Drive folder, trains with a wall-time guard, evaluates 1,000 held-out games and creates a shareable zip on Drive. The training time limit does not include final evaluation/export; interruptions, runtime limits and Drive outages are beyond the notebook's control. Tests and short local simulations ran here; mounting Drive and the actual Colab runtime have not been tested.

## Checkpoints and recovery

`latest.pt` contains online/target model, optimizer, learning-rate state, counters, update credit, and Python/NumPy/Torch/action RNG states. `best.pt` is weight-only and is promoted only on improved mean score over the same evaluation seeds; metadata is in `best.json`. `replay.npz` is saved less frequently than `latest.pt` to limit I/O. On an interrupted session, run the same training command with `--resume` and a larger total-step budget. Use trusted checkpoint files only: full checkpoints use Python pickle. For a self-contained full checkpoint, `artifacts/training_checkpoint.pt` contains the selected run's optimizer and counters but **not** its replay buffer.

Resume is practical recovery, **not bit-for-bit continuation**: environment states, pending n-step queues and elapsed wall time are not stored, environments restart and replay can be older than the latest checkpoint. Without a replay file, warmup runs again. Changing config on resume changes the schedule and is the user's responsibility. Copy the entire checkpoint directory to persistent storage; interruption between individual file writes can leave a latest/replay mismatch. Writes to each file use a temporary file and atomic replacement.

## Android / Pydroid 3

Copy `android/snake_runner.py`, `artifacts/snake_final.json` and `artifacts/snake_final_config.json` to the phone. No NumPy or PyTorch is needed there. The runner exposes `Runner.from_json(path)`, `Runner.act(observation)`, and `make_features(board_size, body, direction, food)`; body consists of row-major cell indices, head first, and directions are up/right/down/left = 0/1/2/3. Pass the relative action back into the game. The config specifies feature order and scaling. `python -m snakerl export` writes a `.pt`, JSON weights and JSON configuration. The optional dueling architecture deliberately fails export rather than silently producing incomplete weights.

The included exported model was checked on 1,000 actual game states: action agreement was exact and max absolute Q-value difference between PyTorch and pure Python was 1.86e-6; feature extraction also matched. Tests exercise exported prediction and feature parity independently. JSON rounding and different arithmetic precision can create small differences near action ties.

## Layout

- `snakerl/env.py`, `vecenv.py`: seeded game and parallel collection.
- `model.py`, `agent.py`, `replay.py`: network, Double DQN update, per-env n-step replay.
- `trainer.py`, `checkpoint.py`, `evaluation.py`, `export.py`: training lifecycle.
- `android/`: standalone dependency-free inference and feature extraction.
- `tests/`, `benchmarks/`, `experiments/`, `artifacts/`: tests, measured results and selected model.
- `scripts/build_notebook.py`: regenerates the notebook. `scripts/benchmark.py` benchmarks the current code.

## Import, play and fine-tune

Install locally with `pip install .`. The included pretrained MLP is 10×10 only. A minimal PyTorch/NumPy example:

```python
from snakerl import load_pretrained
from snakerl.env import SnakeEnv
policy = load_pretrained()
env = SnakeEnv(); env.reset()
print("relative action:", policy.act(env))
```

Dependency-free Python example (run from the repository; copy `android/snake_runner.py` and the JSON to the phone):

```python
from android.snake_runner import Runner, SnakeGame, make_features
runner = Runner.from_json("artifacts/snake_final.json")
game = SnakeGame(n=10, seed=0)
obs = make_features(game.n, game.body, game.direction, game.food)
print("relative action:", runner.act(obs))
```

Or play a complete game with `python play.py`. Initialize a new training run with `python -m snakerl train --model-type mlp --init-weights artifacts/snake_final.pt --checkpoint-dir my_run`. This loads only weights, not optimizer, replay, steps or RNG; it cannot be combined with `--resume`. `--model-type conv --init-weights path/to/conv.pt` works with compatible conv weights. No pretrained conv weights are included.

The experimental full-board `conv` model supports an egocentric padded grid, residual convolutions, pooled global context and fatal-action masking. Use smaller `--buffer-capacity` (e.g. 10000) to control replay memory. `snakerl.numpy_conv.export_numpy` and `NumpyConv` provide NumPy-only inference for conv; the pure-Python Android runner is MLP-only. No conv-vs-MLP comparison has been completed. See `MODEL_CARD.md`. Initial Drive authorization can require an interactive Google prompt; the unattended notebook expects a project zip already at `MyDrive/SnakeRL/project.zip`.

### Nonlinear context-head experiment

`conv_context` changes only the old conv action head from one linear 1×1 layer to a 1×1 layer, ReLU, then a 1×1 output. In the old head shared global and scalar features cancel from action differences; the new head can condition action preferences on them. This architectural hypothesis is **not** evidence of better scores. Its larger parameter count is inherent to the head change. The experimental notebook `SnakeRL_Context_Experiment.ipynb` trains fresh runs in separate Drive folders; no old conv checkpoint is loaded or overwritten. NumPy export and `load_pretrained(..., model_type="conv_context")` support the new head; old weights are incompatible. The old 20,000,000 comparison seeds are no longer a pristine final holdout after model selection and inspection. Run multiple training seeds and use an untouched seed set for final conclusions.

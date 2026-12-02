"""Configuration objects for SnakeRL.

All training, environment and evaluation knobs live here so that a run can be
reproduced from a single serialisable dictionary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class EnvConfig:
    board_size: int = 10
    # An episode ends after this many moves without food.  The default matches
    # the original notebook (2 * number of cells).
    starve_steps: Optional[int] = None
    # "potential": potential-inspired distance shaping (recommended)
    # "legacy":    the original notebook's +/-0.02 Manhattan shaping
    # "none":      no shaping
    reward_mode: str = "potential"
    shaping_scale: float = 1.0
    shaping_gamma: float = 0.99
    seed: int = 0

    def resolved_starve_steps(self) -> int:
        return self.starve_steps if self.starve_steps is not None else 2 * self.board_size ** 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    # --- run control ---
    model_type: str = "mlp"
    num_envs: int = 128
    total_env_steps: int = 20_000_000   # aggregate transitions across all envs
    max_minutes: Optional[float] = None  # wall-clock stop (useful in Colab)
    seed: int = 0
    device: str = "auto"                 # "auto", "cpu" or "cuda"
    torch_threads: int = 2

    # --- optimisation ---
    gamma: float = 0.99
    n_step: int = 3
    lr: float = 1e-3
    min_lr_fraction: float = 0.1
    batch_size: int = 256
    buffer_capacity: int = 200_000
    warmup_transitions: int = 10_000
    train_every_transitions: int = 128   # one gradient update per N env transitions
    grad_clip: float = 10.0
    target_sync_updates: int = 250
    hidden_size: int = 128
    dueling: bool = False

    # --- exploration ---
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 500_000      # aggregate env transitions
    epsilon_override: Optional[float] = None  # for fine-tuning a loaded policy

    # --- evaluation / checkpoints ---
    checkpoint_dir: str = "checkpoints"
    save_every_seconds: float = 60.0
    save_replay: bool = True
    replay_save_every_seconds: float = 300.0
    eval_every_env_steps: int = 1_000_000
    eval_games: int = 100
    eval_seed_base: int = 10_000_000
    log_every_seconds: float = 15.0

    env: EnvConfig = field(default_factory=EnvConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        data = dict(data)
        env = data.pop("env", None)
        cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        if env is not None:
            cfg.env = EnvConfig(**{k: v for k, v in env.items() if k in EnvConfig.__dataclass_fields__})
        return cfg

    def progress(self, global_env_steps: int, elapsed_seconds: float) -> float:
        """Training progress in [0, 1] used by the LR schedule."""
        step_progress = global_env_steps / max(1, self.total_env_steps)
        if self.max_minutes:
            time_progress = elapsed_seconds / max(1e-9, self.max_minutes * 60.0)
            return min(1.0, max(step_progress, time_progress))
        return min(1.0, step_progress)


@dataclass
class EvalConfig:
    games: int = 500
    seed_base: int = 10_000_000
    board_size: int = 10
    starve_steps: Optional[int] = None
    batch_size: int = 256
    output_dir: str = "eval_results"
    device: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

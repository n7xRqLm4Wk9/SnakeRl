"""Command-line entry points used by the Colab notebook and local runs."""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional

from .checkpoint import CheckpointManager
from .config import EnvConfig, EvalConfig, TrainConfig
from .evaluation import format_summary, run_greedy_episodes, save_results
from .export import export_model
from .trainer import Trainer


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SnakeRL")
    parser.add_argument("--model-type", choices=["mlp", "conv", "conv_context"], default="mlp")
    parser.add_argument("--init-weights", help="Initialize a fresh run from weights-only .pt")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=20_000_000)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-replay-save", action="store_true")
    parser.add_argument("--reward-mode", choices=["potential", "legacy", "none"], default="potential")
    parser.add_argument("--board-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-capacity", type=int, default=200_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--train-every", type=int, default=128)
    parser.add_argument("--target-sync-updates", type=int, default=250)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dueling", action="store_true")
    parser.add_argument("--eps-decay-steps", type=int, default=500_000)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--eval-every-steps", type=int, default=1_000_000)
    parser.add_argument("--device", default="auto")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        model_type=args.model_type,
        num_envs=args.num_envs,
        total_env_steps=args.total_steps,
        max_minutes=args.max_minutes,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        save_replay=not args.no_replay_save,
        gamma=args.gamma,
        n_step=args.n_step,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        warmup_transitions=args.warmup,
        train_every_transitions=args.train_every,
        target_sync_updates=args.target_sync_updates,
        hidden_size=args.hidden_size,
        dueling=args.dueling,
        eps_decay_steps=args.eps_decay_steps,
        eval_games=args.eval_games,
        eval_every_env_steps=args.eval_every_steps,
        device=args.device,
        env=EnvConfig(board_size=args.board_size, reward_mode=args.reward_mode),
    )


def train_main(argv: Optional[list] = None) -> None:
    args = build_train_parser().parse_args(argv)
    config = config_from_args(args)
    trainer = Trainer(config, resume=args.resume, init_weights=args.init_weights)
    trainer.train()


def evaluate_main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SnakeRL checkpoint")
    parser.add_argument("checkpoint", help="Path to a .pt weights or full checkpoint file")
    parser.add_argument("--model-type", choices=["mlp", "conv", "conv_context"], default="mlp")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--seed-base", type=int, default=10_000_000)
    parser.add_argument("--board-size", type=int, default=10)
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--label", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    config = TrainConfig(device=args.device, hidden_size=128, model_type=args.model_type, env=EnvConfig(board_size=args.board_size))
    from .agent import DQNAgent
    agent = DQNAgent(config)
    checkpoint = None
    try:
        checkpoint = __import__("torch").load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = __import__("torch").load(args.checkpoint, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        agent.load_state_dict(checkpoint["model"])
    elif isinstance(checkpoint, dict) and "online" in checkpoint:
        agent.load_state_dict(checkpoint)
    else:
        agent.load_weights(checkpoint)
    env_config = EnvConfig(board_size=args.board_size, reward_mode="none")
    result = run_greedy_episodes(agent, env_config, args.games, args.seed_base)
    label = args.label or os.path.splitext(os.path.basename(args.checkpoint))[0]
    paths = save_results(result, args.output_dir, label)
    print(format_summary(result))
    print("saved", paths)


def export_main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Export a SnakeRL model to JSON")
    parser.add_argument("checkpoint", help="Path to weights or a full checkpoint")
    parser.add_argument("--model-type", choices=["mlp", "conv", "conv_context"], default="mlp")
    parser.add_argument("--output-dir", default="export")
    parser.add_argument("--prefix", default="snake_best")
    parser.add_argument("--board-size", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=128)
    args = parser.parse_args(argv)

    import torch
    from .agent import DQNAgent
    config = TrainConfig(device="cpu", hidden_size=args.hidden_size, model_type=args.model_type, env=EnvConfig(board_size=args.board_size))
    agent = DQNAgent(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        agent.load_state_dict(checkpoint["model"])
    elif isinstance(checkpoint, dict) and "online" in checkpoint:
        agent.load_state_dict(checkpoint)
    else:
        agent.load_weights(checkpoint)
    if args.model_type in ("conv", "conv_context"):
        from .numpy_conv import export_numpy
        os.makedirs(args.output_dir, exist_ok=True)
        path = os.path.join(args.output_dir, args.prefix + ".npz")
        export_numpy(agent.online, path)
        paths = {"numpy_weights": path}
    else:
        paths = export_model(agent, args.output_dir, board_size=args.board_size, prefix=args.prefix)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    import sys
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    argv = sys.argv[2:]
    if command == "train":
        train_main(argv)
    elif command == "evaluate":
        evaluate_main(argv)
    elif command == "export":
        export_main(argv)
    else:
        raise SystemExit(f"unknown command: {command}")

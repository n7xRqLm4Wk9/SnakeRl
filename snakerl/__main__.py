from .cli import *  # noqa: F401,F403
import sys

from .cli import evaluate_main, export_main, train_main

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    argv = sys.argv[2:]
    {"train": train_main, "evaluate": evaluate_main, "export": export_main}[command](argv)

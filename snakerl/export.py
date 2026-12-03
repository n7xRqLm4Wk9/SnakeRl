"""Export a trained network for the Pydroid 3 runner.

JSON layout (unchanged from the original notebook for backward compatibility):
    {"f1.weight": [[...]], "f1.bias": [...], "f2.weight": ..., "f3.bias": ...}

A companion config file describes the architecture and observation format.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import torch

from .env import N_ACTIONS, N_FEATURES


OBSERVATION_SPEC = {
    "size": N_FEATURES,
    "dtype": "float32",
    "action_order": ["straight", "right", "left"],
    "per_action_features": [
        "collision",
        "tail_reachable",
        "reachable_area_fraction",
        "area_at_least_length",
        "food_distance_fraction",
        "is_shortest_food_path",
    ],
    "global_features": [
        "food_forward_positive", "food_forward_negative",
        "food_right_positive", "food_right_negative",
        "food_forward_offset_fraction", "food_right_offset_fraction",
        "length_fraction",
    ],
    "actions": {
        "count": N_ACTIONS,
        "meaning": "relative turn: 0=straight, 1=right, 2=left",
    },
    "normalization": {
        "area_fraction": "area / board_cells",
        "food_distance_fraction": "distance / board_cells, 1.0 if unreachable",
        "offsets": "signed cells / board_size",
        "length_fraction": "length / board_cells",
    },
}


def export_weights(state_dict: Dict[str, torch.Tensor], path: str) -> Dict:
    weights = {}
    for name, tensor in state_dict.items():
        if not name.startswith(("f1.", "f2.", "f3.")):
            continue
        weights[name] = tensor.detach().cpu().tolist()
    with open(path, "w") as handle:
        json.dump(weights, handle)
    return weights


def export_config(path: str, architecture: Dict, board_size: int = 10,
                  extra: Optional[Dict] = None) -> Dict:
    config = {
        "format_version": 2,
        "board_size": board_size,
        "network": architecture,
        "observation": OBSERVATION_SPEC,
        "preprocessing": "none; feed raw float32 values in the documented order",
        "inference": "argmax over Q values, no exploration",
        "pytorch_required": False,
    }
    if extra:
        config.update(extra)
    with open(path, "w") as handle:
        json.dump(config, handle, indent=2)
    return config


def export_model(agent, output_dir: str, board_size: int = 10,
                 prefix: str = "snake_best", extra: Optional[Dict] = None) -> Dict[str, str]:
    if agent.online.architecture_dict().get("type") in ("conv", "conv_context"):
        raise ValueError("Use snakerl.numpy_conv.export_numpy for conv; JSON Android export is MLP only")
    if agent.online.architecture_dict().get("dueling"):
        raise ValueError("Android export supports the standard non-dueling network only")
    os.makedirs(output_dir, exist_ok=True)
    weights_path = os.path.join(output_dir, f"{prefix}.json")
    config_path = os.path.join(output_dir, f"{prefix}_config.json")
    checkpoint_path = os.path.join(output_dir, f"{prefix}.pt")
    torch.save(agent.online.state_dict(), checkpoint_path)
    export_weights(agent.online.state_dict(), weights_path)
    export_config(config_path, agent.online.architecture_dict(), board_size, extra)
    return {"weights": weights_path, "config": config_path, "checkpoint": checkpoint_path}

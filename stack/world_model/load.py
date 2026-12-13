"""Checkpoint -> model. A checkpoint holds ``model_args`` (the constructor arguments) and ``state_dict`` (weights and field scales)."""
import os
from pathlib import Path

import numpy as np
import torch

from .model import BoxDynamics

CHECKPOINTS = Path(os.environ.get('STACK_CHECKPOINTS') or Path(__file__).resolve().parents[2] / 'checkpoints')


def load_model(name, device = 'cuda'):
    """``checkpoints/<name>.pt`` -> ``(model, model_args)``, the model in eval mode."""
    saved = torch.load(CHECKPOINTS / f'{name}.pt', map_location = device, weights_only = True)
    args = dict(saved['model_args'])
    model = BoxDynamics(**{**args, 'spans': tuple(args['spans'])}).to(device)
    model.load_state_dict(saved['state_dict'])
    return model.eval(), args


def quat_to_rot6d(quat):
    """Quaternions wxyz ``(..., 4)`` -> rot6d ``(..., 6)``: the first two columns of R, column after column."""
    w, x, y, z = np.moveaxis(quat / np.linalg.norm(quat, axis = -1, keepdims = True), -1, 0)
    col0 = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)), axis = -1)
    col1 = np.stack((2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)), axis = -1)
    return np.concatenate((col0, col1), axis = -1)

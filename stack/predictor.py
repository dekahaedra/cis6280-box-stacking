"""The learned world model as a batch simulator of one box.

    wm = WorldModel("wm_stage3")
    xyz, rot6d = wm.rollout(history, prev, hand, lengths)       # B candidate hand trajectories -> B box trajectories
"""
import numpy as np
import torch

from .world_model import load_model, quat_to_rot6d


class WorldModel:
    """A trained world model (``checkpoints/<name>.pt``)."""

    def __init__(self, name, device = 'cuda'):
        self.model, args = load_model(name, device)
        self.device, self.name = device, name
        self.points = args['num_points']                           # hand points this model reads: the first 5 are the fingertips
        self.use_others = args['num_others'] > 0

    @torch.no_grad()
    def rollout(self, history, prev, hand, lengths):
        """Predict the box in slot 0 under B commanded hand trajectories; the other boxes stay where they are.

        history     (C, O, 7)       poses (xyz + quaternion wxyz) of all boxes over the last C steps, the box to predict in slot 0
        prev        (O, 7)          their poses one step before the history
        hand        (B, C + H, 22, 3)   commanded hand points: the C history steps, then the H steps to predict
        lengths     (O, 3)          side lengths

        Returns ``xyz (B, H, 3)`` and ``rot6d (B, H, 6)`` on the model's device."""
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype = torch.float32, device = self.device)
        hand = tensor(hand)[:, :, :self.points]
        batch, steps = hand.shape[:2]
        context = len(history)

        xyz, rot6d = tensor(history[:, :, :3]), tensor(quat_to_rot6d(np.asarray(history[:, :, 3:], float)))
        prev_xyz, prev_rot6d = tensor(prev[:, :3]), tensor(quat_to_rot6d(np.asarray(prev[:, 3:], float)))
        lengths = tensor(lengths)

        others = None
        if self.use_others:         # static at their last true pose, over all C + H steps
            others = (xyz[-1, 1:, None].expand(batch, -1, steps, -1), rot6d[-1, 1:, None].expand(batch, -1, steps, -1), lengths[1:].expand(batch, -1, -1))

        return self.model.rollout(
            xyz[:, 0].expand(batch, context, 3), rot6d[:, 0].expand(batch, context, 6), hand, lengths[0].expand(batch, 3),
            others, (prev_xyz[0].expand(batch, 3), prev_rot6d[0].expand(batch, 6))
        )


def tilt_deg(rot6d):
    """rot6d ``(..., 6)`` -> angle between the box's own z axis and the vertical, either way up ``(...)`` [deg]."""
    up = rot6d[..., 0] * rot6d[..., 4] - rot6d[..., 1] * rot6d[..., 3]          # z component of col0 x col1
    return torch.rad2deg(torch.acos(up.abs().clamp(max = 1.)))

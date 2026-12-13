"""Rotation helpers (torch). Orientations are kept in the continuous 6D representation of Zhou et al. (CVPR 2019):
the first two columns of the rotation matrix, recovered with Gram-Schmidt."""
from __future__ import annotations

import torch
from torch import Tensor


def rotmat_to_rot6d(R: Tensor) -> Tensor:
    """Rotation matrix ``(..., 3, 3)`` -> 6D rep ``(..., 6)``: first two columns stacked as [col0, col1]."""
    cols = R[..., :, :2].transpose(-1, -2)  # (..., 2, 3): row k = column k
    return cols.reshape(*R.shape[:-2], 6)


def rot6d_to_rotmat(x: Tensor) -> Tensor:
    """6D rep ``(..., 6)`` -> rotation matrix ``(..., 3, 3)`` via Gram-Schmidt."""
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = a2 / a2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # columns


IDENTITY_ROT6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # rotmat_to_rot6d(I): columns 0 and 1 of the identity


def rot6d_offset_to_rotmat(offset: Tensor) -> Tensor:
    """``(..., 6)`` offset from the identity 6D rep -> rotation (Gram-Schmidt of ``I6 + offset``; 0 -> identity)."""
    return rot6d_to_rotmat(offset + offset.new_tensor(IDENTITY_ROT6D))


def so3_log(R: Tensor) -> Tensor:
    """Rotation matrix ``(..., 3, 3)`` -> rotation vector (axis * angle) ``(..., 3)``, for angles below pi."""
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    sin_t = w.norm(dim=-1) / 2.0
    cos_t = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) / 2.0
    theta = torch.atan2(sin_t, cos_t)
    scale = torch.where(sin_t > 1e-8, theta / (2.0 * sin_t.clamp_min(1e-12)), torch.full_like(theta, 0.5))
    return w * scale[..., None]

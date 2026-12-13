"""The learned world model: where one box goes under a commanded hand trajectory. Inference only.

One token per control step: the box's state and what surrounds it, written in the box's own frame, each field divided by
one stored scale. A banded causal transformer reads a short history of tokens and outputs the box's pose increment into
the next step, which is added to the pose and fed back (``rollout``). The step keeps a bounded cache of past keys and
values, so every step embeds one new token.

    model = BoxDynamics(num_points = 22, table = True, num_others = 3, contacts = True)
    xyz, rot6d = model.rollout(xyz, rot6d, points, lengths, others, prev)

Shapes: B batch, T steps, K hand points, D model width. World frame, metres, unless a line says body frame.

    xyz         (B, C, 3)       box position over the C steps that are given
    rot6d       (B, C, 6)       box orientation: the first two columns of R, column after column
    points      (B, T, K, 3)    commanded hand points. step t holds the hand at t; step t + 1 is the command issued at t
    lengths     (B, 3)          box side lengths, full not half
    others      a tuple of the M other boxes: xyz (B, M, T, 3), rot6d (B, M, T, 6), lengths (B, M, 3)
    prev        a tuple, the pose before step 0: xyz (B, 3), rot6d (B, 6). Without it the box is at rest in step 0
"""
from __future__ import annotations

import torch
from torch import cat, einsum, nn
from torch.nn import Module

from einops import rearrange, repeat

from .rotation import IDENTITY_ROT6D, rot6d_offset_to_rotmat, rot6d_to_rotmat, rotmat_to_rot6d, so3_log
from .transformer import CausalTransformer

# corner c -> sign of (x, y, z): bit 2 -> x, bit 1 -> y, bit 0 -> z, set = + side
_CORNER_SIGNS = torch.tensor([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype = torch.float32) * 2.0 - 1.0


def box_verts(pose, half_extents):
    """The 8 world-frame corners of a box with ``half_extents`` ``(..., 3)`` at a pose ``(..., 9)`` (xyz + rot6d), flattened to ``(..., 24)``."""
    R = rot6d_to_rotmat(pose[..., 3:9])                                       # (..., 3, 3)
    local = _CORNER_SIGNS.to(pose) * half_extents[..., None, :]              # (..., 8, 3)
    world = pose[..., None, :3] + torch.einsum("...ij,...cj->...ci", R, local)
    return world.reshape(*pose.shape[:-1], 24)

# helpers

def exists(v):
    return v is not None

def to_body(rotmat, v):
    """World vectors ``(B, T, ..., 3)`` -> the body frame of each step's rotation ``(B, T, 3, 3)``: ``R^T v``."""
    return einsum('b n i j, b n ... i -> b n ... j', rotmat, v)

def to_world(rotmat, v):
    """Body-frame vectors ``(B, T, ..., 3)`` -> world, by each step's rotation ``(B, T, 3, 3)``: ``R v``."""
    return einsum('b n i j, b n ... j -> b n ... i', rotmat, v)

def box_corners(lengths):
    """Box side lengths ``(B, 3)`` -> its 8 corners in the body frame ``(B, 8, 3)``."""
    identity = lengths.new_tensor((0., 0., 0., *IDENTITY_ROT6D)).expand(lengths.shape[0], 9)
    return rearrange(box_verts(identity, lengths / 2), 'b (c d) -> b c d', d = 3)

def box_sdf(points, half):
    """Points in the body frame of a box ``(..., 3)``, its half side lengths ``(..., 3)`` (broadcast) -> the contact of
    each point with the box, exact: ``(depth (...), closest (..., 3), normal (..., 3))``.

    depth    signed distance to the surface: positive outside, negative inside
    closest  the nearest point of the surface, body frame
    normal   outward unit normal there, so that ``points = closest + depth * normal``. Inside: the axis of the nearest face
    """
    half = half.expand_as(points)
    excess = points.abs() - half                                                    # per axis: > 0 beyond that pair of faces
    sign = torch.where(points >= 0, 1., -1.).to(points.dtype)

    nearest_face = torch.nn.functional.one_hot(excess.argmax(dim = -1), 3).bool()   # inside: the face to leave through
    inside = (excess <= 0).all(dim = -1, keepdim = True)

    closest = torch.where(inside, torch.where(nearest_face, sign * half, points), torch.maximum(torch.minimum(points, half), -half))
    offset = points - closest
    distance = offset.norm(dim = -1, keepdim = True)

    depth = torch.where(inside, -distance, distance)
    normal = torch.where(inside | (distance == 0), nearest_face * sign, offset / distance.clamp(min = 1e-12))
    return depth[..., 0], closest, normal

def near_contact(depth, point, normal, reach):
    """A contact candidate -> the same with everything beyond ``reach`` [m] hidden: the
    point and the normal are zero there (a unit normal marks a live candidate) and the depth stays at ``reach``."""
    near = (depth <= reach)[..., None]
    return depth.clamp(max = reach), point * near, normal * near

class BoxDynamics(Module):
    """Embed -> banded causal transformer -> decode, one token per step.

    token  ``(B, 1, 33 + 6K)``  (``33 + 3K`` without ``lookahead``; + 8 with ``table``; + 24M with ``num_others = M``; more with ``contacts``), see ``fields``
    output ``(B, 1, 9)``        normalised increment into the next step: body-frame position 3 + rot6d offset 6
    """

    def __init__(
        self,
        *,
        num_points = 22,                    # hand points per step
        dim = 384,                          # 6 blocks x 384, 12 heads, 4x mlp, no qk-norm
        heads = 12,
        ff_mult = 4,
        qk_norm = False,
        spans = (3, 3, 3, 2, 2, 2),         # steps each block attends over, itself included. history = 1 + sum(span - 1) = 10
        max_steps = 2048,                   # longest rollout
        lookahead = True,                   # also feed where the hand points go next: the action
        table = False,                      # also feed the height of the box corners above the table, z = 0
        num_others = 0,                     # also feed the corners of this many other boxes
        contacts = False,                   # also feed contact candidates (point, normal, signed depth): hand-box, box-table, box-box
        contact_reach = 0.12,               # [m] candidates farther than this are hidden
        gravity = (0., 0., -9.81),
    ):
        super().__init__()
        num_fingertips = num_points
        self.lookahead, self.table, self.num_others = lookahead, table, num_others
        self.contacts, self.contact_reach = contacts, contact_reach

        self.register_buffer('gravity', torch.tensor(gravity))

        # one rms scale per field, inputs and outputs alike: stored in the checkpoint

        contact_fields = tuple(f'{pair}_{part}' for pair in ('table', 'box', 'obox', 'tip') for part in ('depth', 'point', 'normal'))

        for name in ('corners', 'gravity', 'vel', 'omega', 'height', 'others', 'fingertips', 'delta_xyz', 'delta_rot6d', *contact_fields):
            self.register_buffer(f'{name}_scale', torch.ones(()))

        dim_in = 8 * 3 + 3 + 3 + 3 + 8 * table + 24 * num_others + num_fingertips * 3 * (2 if lookahead else 1)
        dim_in += contacts * 7 * (8 + 16 * num_others + num_fingertips * (2 if lookahead else 1))       # per candidate: depth 1, point 3, normal 3

        self.to_embed = nn.Linear(dim_in, dim)
        self.transformer = CausalTransformer(dim, heads, dim * ff_mult, max_seq_len = max_steps, spans = spans, qk_norm = qk_norm)
        self.to_deltas = nn.Linear(dim, 3 + 6)

        self.history = self.transformer.receptive_field

    def scale(self, name):
        """The rms scale of a field -> scalar buffer ``()``."""
        return getattr(self, f'{name}_scale')

    def fields(self, xyz, rot6d, prev_xyz, prev_rot6d, fingertips, next_fingertips, lengths, others = None):
        """One set of N steps -> the fields of each step in its own object frame, unscaled, and its rotation.

        xyz, prev_xyz               (B, N, 3)       the pose of each step, and of the step before it
        rot6d, prev_rot6d           (B, N, 6)
        fingertips, next_fingertips (B, N, K, 3)    the hand at each step, and at the step after it
        lengths                     (B, 3)
        others                      xyz (B, M, N, 3), rot6d (B, M, N, 6), lengths (B, M, 3): the other boxes at each step

        Returns ``(fields, rotmat)``, ``rotmat`` ``(B, N, 3, 3)``, and ``fields`` in token order:
            corners          (B, N, 8, 3)   body-frame box corners, constant over steps
            gravity          (B, N, 3)      R^T g
            vel              (B, N, 3)      R^T (xyz - prev_xyz), per step not per second
            omega            (B, N, 3)      R^T log(R R_prev^T), per step
            height           (B, N, 8)      world z of the box corners: their height above the table. only with ``table``
            others           (B, N, 8M, 3)  R^T (corner - xyz) for the corners of the other boxes. only with ``num_others``
            fingertips       (B, N, K, 3)   R^T (fingertips - xyz)
            fingertips_next  (B, N, K, 3)   R^T (next_fingertips - xyz), only with ``lookahead``

        With ``contacts``, contact candidates follow: per candidate a signed ``depth`` [m] (< 0: penetration), the contact
        ``point`` on the other surface and the unit ``normal`` there (out of that surface), both in the object frame,
        hidden beyond ``contact_reach`` (``near_contact``). All are exact for boxes, and the hand ones use the commanded hand:
            table_depth / _point / _normal  (B, N, 8)  / (.., 3)   each box corner against the table plane z = 0
            box_*                           (B, N, 8M) / (.., 3)   each box corner against every other box (only with ``num_others``)
            obox_*                          (B, N, 8M) / (.., 3)   each corner of every other box against this box
            tip_*                           (B, N, K)  / (.., 3)   each hand point against this box
            tip_*_next                      (B, N, K)  / (.., 3)   the same for the hand points of the next step, only with ``lookahead``
        """

        rotmat, prev_rotmat = rot6d_to_rotmat(rot6d), rot6d_to_rotmat(prev_rot6d)
        batch, n = rotmat.shape[:2]

        corners = repeat(box_corners(lengths), 'b c d -> b n c d', n = n)

        fields = dict(
            corners = corners,
            gravity = to_body(rotmat, self.gravity.expand(batch, n, 3)),
            vel = to_body(rotmat, xyz - prev_xyz),
            omega = to_body(rotmat, so3_log(rotmat @ prev_rotmat.mT))
        )

        if self.table:
            fields.update(height = xyz[:, :, None, 2] + to_world(rotmat, corners)[..., 2])

        if self.num_others > 0:
            others_xyz, others_rot6d, others_lengths = others
            others_corners = rearrange(box_corners(rearrange(others_lengths, 'b m d -> (b m) d')), '(b m) c d -> b m 1 c d', b = batch)
            others_corners = others_xyz[..., None, :] + einsum('b m n i j, b m n c j -> b m n c i', rot6d_to_rotmat(others_rot6d), others_corners.expand(-1, -1, n, -1, -1))
            fields.update(others = to_body(rotmat, rearrange(others_corners, 'b m n c d -> b n (m c) d') - xyz[:, :, None]))

        fields.update(fingertips = to_body(rotmat, fingertips - xyz[:, :, None]))

        if self.lookahead:
            fields.update(fingertips_next = to_body(rotmat, next_fingertips - xyz[:, :, None]))

        if self.contacts:
            fields.update(self.contact_fields(fields, xyz, rotmat, lengths, others))

        return fields, rotmat

    def contact_fields(self, fields, xyz, rotmat, lengths, others = None):
        """The contact candidates of ``fields`` (see there), from its ``corners``, ``others`` and ``fingertips``."""
        reach, half = self.contact_reach, lengths[:, None, None] / 2            # half (B, 1, 1, 3)
        batch, n = rotmat.shape[:2]
        corners, out = fields['corners'], {}

        def add(name, depth, point, normal):
            out.update(zip((f'{name.replace("#", "_depth")}', f'{name.replace("#", "_point")}', f'{name.replace("#", "_normal")}'), near_contact(depth, point, normal, reach)))

        # box corners against the table: the foot of each corner on the plane, and the plane's normal, in the object frame

        up = to_body(rotmat, xyz.new_tensor((0., 0., 1.)).expand(batch, n, 3))[:, :, None]      # (B, N, 1, 3)
        height = xyz[:, :, None, 2] + to_world(rotmat, corners)[..., 2]
        add('table#', height, corners - height[..., None] * up, up.expand_as(corners))

        if self.num_others > 0:
            others_xyz, others_rot6d, others_lengths = others
            others_rotmat = rot6d_to_rotmat(others_rot6d)                           # (B, M, N, 3, 3)
            others_half = others_lengths[:, :, None, None] / 2                      # (B, M, 1, 1, 3)

            # this box's corners against each other box: computed in that box's frame, brought back to this one's

            world = xyz[:, :, None] + to_world(rotmat, corners)                     # (B, N, 8, 3)
            there = einsum('b m n i j, b m n c i -> b m n c j', others_rotmat, world[:, None] - others_xyz[..., None, :])
            depth, point, normal = box_sdf(there, others_half)
            point = others_xyz[..., None, :] + einsum('b m n i j, b m n c j -> b m n c i', others_rotmat, point)
            normal = einsum('b m n i j, b m n c j -> b m n c i', others_rotmat, normal)
            point, normal = (rearrange(t, 'b m n c d -> b n (m c) d') for t in (point, normal))
            add('box#', rearrange(depth, 'b m n c -> b n (m c)'), to_body(rotmat, point - xyz[:, :, None]), to_body(rotmat, normal))

            # the corners of the other boxes against this box

            add('obox#', *box_sdf(fields['others'], half))

        add('tip#', *box_sdf(fields['fingertips'], half))

        if self.lookahead:
            add('tip#_next', *box_sdf(fields['fingertips_next'], half))

        return out

    def tokens(self, fields):
        """``fields`` -> each divided by its scale, flattened, side by side: ``(B, N, 33 + 6K)``."""
        tokens = [rearrange(value / self.scale(name.removesuffix('_next')), 'b n ... -> b n (...)') for name, value in fields.items()]
        return cat(tokens, dim = -1)

    def embed(self, fields):
        """``fields`` -> ``(B, N, D)``."""
        return self.to_embed(self.tokens(fields))

    @torch.no_grad()
    def rollout(self, xyz, rot6d, fingertips, lengths, others = None, prev = None):
        """Autoregressive rollout: every prediction is fed back, one token per step over a bounded key / value cache.

        xyz         (B, C, 3)       the poses of the first C steps. C = 1 at test time: the initial pose, at rest
        rot6d       (B, C, 6)
        fingertips  (B, T, K, 3)    the hand of ALL T steps, the C given ones included
        lengths     (B, 3)
        others      the other boxes over ALL T steps: they are read, not predicted
        prev        the pose before step 0

        Returns ``(xyz, rot6d)``: ``(B, T - C, 3)`` and ``(B, T - C, 6)``, the poses of steps C .. T-1.
        """

        observed, total = xyz.shape[1], fingertips.shape[1]
        cache = None

        first_xyz, first_rot6d = (t[:, None] for t in prev) if exists(prev) else (xyz[:, :1], rot6d[:, :1])

        for step in range(total - 1):
            now = slice(step, step + 1)
            prev_xyz, prev_rot6d = (xyz[:, (step - 1):step], rot6d[:, (step - 1):step]) if step > 0 else (first_xyz, first_rot6d)

            fields, rotmat = self.fields(
                xyz[:, now], rot6d[:, now], prev_xyz, prev_rot6d, fingertips[:, now], fingertips[:, (step + 1):(step + 2)], lengths,
                (others[0][:, :, now], others[1][:, :, now], others[2]) if exists(others) else None
            )

            hidden, cache = self.transformer.step(self.embed(fields), cache)

            if step + 1 < observed:
                continue

            delta_xyz, delta_rot6d = self.to_deltas(hidden).split((3, 6), dim = -1)

            next_xyz = xyz[:, -1:] + to_world(rotmat, delta_xyz * self.scale('delta_xyz'))
            next_rot6d = rotmat_to_rot6d(rotmat @ rot6d_offset_to_rotmat(delta_rot6d * self.scale('delta_rot6d')))

            xyz, rot6d = cat((xyz, next_xyz), dim = 1), cat((rot6d, next_rot6d), dim = 1)

        return xyz[:, observed:], rot6d[:, observed:]

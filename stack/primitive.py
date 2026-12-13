"""One open-loop pick-and-place of the Sharpa hand: 4 searched grasp numbers, everything after the grasp derived.

    pick = pick_context(env, {}, 3, poses, lengths)     # which box, where it is, where it goes: our own rules
    targets, phases = script(theta, pick, env.targets)  # (N, T + 1, 25) actuator targets of N candidates
    hand = HandPoints(env.model, env.qids)(targets)     # (N, T + 1, 22, 3) commanded hand points, world frame
    env.step(actions(targets, pick)[n, t])              # executing candidate n reproduces targets[n] exactly

The simulator integrates actions into actuator targets (targets = clip(targets + action * scale, low, high)), so
the commanded hand of a candidate is known without physics. The script walks the phases of the course's scripted
teacher (cube_pick.mixed_feedback.FeedbackStackController) with its speed limits, but without feedback.

theta (N, 4), the grasp:
    grasp_x, grasp_y, grasp_z   [m]   where the hand grasps, relative to the fixed grasp point on the box
    closure                     [-]   finger closing, 0 = the fixed open pose, 1 = the fixed closed pose

Nothing after the grasp is searched (``derive_place``):
    carry height    the box centre travels at max(18 cm, tower top + box height + 6 cm)
    placement       once the box hangs over the target, its offset from the commanded wrist d = box - wrist is read
                    (from the tracked box pose). The wrist then goes to
                        xy = target_xy - d_xy                               the box centre lands on the target
                        z  = support + height / 2 + 1 mm - d_z              the box bottom ends 1 mm above the surface
                    and the fingers open.
"""
import json
from dataclasses import dataclass

import mujoco
import numpy as np

from cube_pick.sharpa import ROOT as COURSE                     # the course repository: its calibrated grasp file

from .hand import FINGERS, HAND_GEOMS

PARAMS = ('grasp_x', 'grasp_y', 'grasp_z', 'closure')
MEAN = np.array([0., 0., 0., 1.])
STD = np.array([.008, .008, .010, .15])
LOW = np.array([-.03, -.03, -.01, .3])
HIGH = np.array([.03, .03, .03, 1.6])
GAP = .001          # height of the box bottom above the surface at release [m]

# One hand shape for every box and scene: the course's calibrated whole-hand grasp of a 55 mm box (assets/sharpa-size-grasps.json).
_GRASP = next(p for p in json.loads((COURSE / 'assets/sharpa-size-grasps.json').read_text())['profiles'] if p['edge_mm'] == 55)
HAND_OPEN, HAND_CLOSED, GRASP_CENTER = (np.array(_GRASP[key]) for key in ('open', 'closed', 'grasp_center_local'))

PHASES = ('clear', 'approach', 'descend', 'wait', 'close', 'lift', 'transport', 'pause', 'align', 'lower', 'release', 'retreat', 'settle', 'done')
CLOSE, ALIGN, RETREAT, DONE = (PHASES.index(name) for name in ('close', 'align', 'retreat', 'done'))
HOLD = {3: 2, 4: 2, 7: 6, 10: 9, 12: 11, 13: 11}      # phases without wrist motion: the waypoint they stay at
DWELL = np.array([0, 0, 0, 8, 25, 0, 0, 5, 0, 0, 30, 0, 31, 0])       # their length [steps]; settle = the scorer's 3.1 s hands-off window
MOVES = DWELL == 0
MOVES[DONE] = False
LIMITS = np.full((len(PHASES), 3), (.010, .010, .008))            # wrist target step per control step [m], the teacher's
LIMITS[2, 2] = .004
LIMITS[5], LIMITS[6], LIMITS[8], LIMITS[9] = (.003, .003, .006), (.005, .005, .003), (.0015, .0015, .002), (.0015, .0015, .002)


@dataclass
class Pick:
    index: int              # scene index of the box
    source: np.ndarray      # (3,) its centre
    goal: np.ndarray        # (2,) where its centre should end
    clearance: float        # carry height of the box centre
    support: float          # height of the surface the box is put on: 0 = the table, else the top of the tower
    offset: np.ndarray      # (3,) wrist -> grasp point, world frame
    open: np.ndarray        # (22,) finger targets
    closed: np.ndarray      # (22,)
    low: np.ndarray         # (25,) actuator limits
    high: np.ndarray
    scale: np.ndarray       # (25,) target change of a unit action
    lengths: np.ndarray     # (4, 3) side lengths of every box

    @property
    def target(self):
        """(3,) where the centre of the box should rest."""
        return np.r_[self.goal, self.support + self.lengths[self.index, 2] / 2]


def tilt_deg(quat):
    """Quaternion wxyz -> angle between the box's own z axis and the vertical, either way up [deg]."""
    return float(np.degrees(np.arccos(min(1., abs(1 - 2 * (quat[1] ** 2 + quat[2] ** 2))))))


def find_tower(poses, lengths, zone):
    """The tower that stands at the goal, from box poses alone -> ``(members, xy, top)``: scene indices bottom to top,
    the centre of its top box (the zone centre if empty) and the height of its top face (0 if empty).

    A box joins if it is upright (tilt < 15 deg), its bottom is within 1 cm of the current top and its centre within
    3 cm of the centre of the box below (of the zone centre, for the base)."""
    members, xy, top = [], np.asarray(zone, float), 0.
    while True:
        joins = [i for i in range(len(poses)) if i not in members and tilt_deg(poses[i, 3:]) < 15
                 and abs(poses[i, 2] - lengths[i, 2] / 2 - top) < .01 and np.linalg.norm(poses[i, :2] - xy) < .03]
        if not joins:
            return members, xy, top
        i = min(joins, key = lambda j: np.linalg.norm(poses[j, :2] - xy))
        members.append(i)
        xy, top = poses[i, :2].copy(), poses[i, 2] + lengths[i, 2] / 2


def pick_context(env, attempts, max_attempts, poses, lengths):
    """The next pick-and-place, by our own rules, from the box poses and sizes -> ``Pick``, or None when no box is left.

    box     among the boxes that stand upright on the table outside the tower and were tried fewer than ``max_attempts``
            times: the widest footprint first (every box rests on one at least as wide), then the shortest, then the lowest index
    goal    the centre of the tower's top box, at its top face; the goal-zone centre on the table for the first box
    carry   the box centre travels at max(18 cm, tower top + box height + 6 cm)
    hand    the same open and closed finger poses and grasp point for every box and scene (HAND_OPEN, HAND_CLOSED, GRASP_CENTER)
    """
    attempts = attempts or {}
    members, goal, support = find_tower(poses, lengths, (env.config.goal_x, env.config.goal_y))

    free = [i for i in range(len(poses)) if i not in members and attempts.get(i, 0) < max_attempts and tilt_deg(poses[i, 3:]) < 15
            and abs(poses[i, 2] - lengths[i, 2] / 2) < .01 and abs(poses[i, 0]) < .38 and abs(poses[i, 1]) < .28]
    if not free:
        return None
    index = min(free, key = lambda i: (-lengths[i, 0], lengths[i, 2], i))

    return Pick(index = index, source = poses[index, :3].copy(), goal = goal, clearance = max(.18, support + lengths[index, 2] + .06), support = float(support),
                offset = env.rotation @ GRASP_CENTER, open = HAND_OPEN.copy(), closed = HAND_CLOSED.copy(),
                low = env.low.copy(), high = env.high.copy(), scale = env.action_scale.copy(), lengths = lengths)


def derive_place(box, wrist, pick):
    """The wrist target at which to open the hand, from where the held box is relative to the commanded wrist.

    box     (N, 3)  centre of the held box, hanging over the target (end of the pause)
    wrist   (N, 3)  wrist target at that moment

    With d = box - wrist carried along unchanged: xy = target_xy - d_xy, z = target_z + GAP - d_z. Returns ``(N, 3)``."""
    return pick.target + np.array([0., 0., GAP]) - (np.asarray(box, float) - np.asarray(wrist, float))


def script(theta, pick, start_targets, start_phase = 0, place = None, max_steps = 600):
    """Candidates -> their actuator targets over time.

    theta           (N, 4)
    start_targets   (25,)       the targets in force now
    start_phase     index into PHASES: 0 for a whole pick-and-place, ALIGN to continue once the placement is known
    place           (N, 3)      wrist target at release (``derive_place``). None: the box is assumed to sit in the hand
                                exactly as it sat at the grasp (d = source - grasp wrist)

    The targets do not depend on ``place`` before the align phase. Returns ``targets (N, T + 1, 25)`` (row 0 = start_targets; a candidate
    that finishes early holds its last targets) and ``phases (N, T + 1)`` int: the phase that produces the step out of each row."""
    theta = np.atleast_2d(np.asarray(theta, float))
    n = len(theta)
    rows = np.arange(n)
    g, closure = theta[:, :3], theta[:, 3]

    def point(xy, z):
        return np.concatenate((np.broadcast_to(xy, (n, 2)), np.broadcast_to(z, (n,))[:, None]), axis = 1)

    grasp = pick.source + g - pick.offset
    top = pick.clearance - pick.offset[2]
    lift_z = grasp[:, 2] + pick.clearance - pick.source[2]
    over = pick.goal + g[:, :2] - pick.offset[:2]
    if place is None:
        place = derive_place(np.broadcast_to(pick.source, (n, 3)), grasp, pick) - np.array([0., 0., GAP])

    way = np.zeros((n, len(PHASES), 3))
    way[:, 0], way[:, 1], way[:, 2] = point(start_targets[:2], top), point(grasp[:, :2], top), grasp
    way[:, 5], way[:, 6] = point(grasp[:, :2], lift_z), point(over, lift_z)
    way[:, 8], way[:, 9], way[:, 11] = point(place[:, :2], lift_z), place, point(place[:, :2], top + .04)
    for phase, source in HOLD.items():
        way[:, phase] = way[:, source]
    way = way.clip(pick.low[:3], pick.high[:3])

    closed = np.clip(pick.open + closure[:, None] * (pick.closed - pick.open), pick.low[3:], pick.high[3:])
    opened = np.broadcast_to(pick.open, (n, 22))

    targets = np.tile(np.asarray(start_targets, float), (n, 1))
    phase, age = np.full(n, start_phase), np.zeros(n)
    all_targets, all_phases = [targets.copy()], []

    for _ in range(max_steps):
        if (phase == DONE).all():
            break
        age += 1
        all_phases.append(phase.copy())

        desired = way[rows, phase]
        closing = opened + (closed - opened) * np.minimum(1., age / 15)[:, None]
        opening = closed + (opened - closed) * np.minimum(1., age / 25)[:, None]
        fingers = np.where((phase == 4)[:, None], closing, np.where((phase == 10)[:, None], opening, np.where(((phase >= 5) & (phase <= 9))[:, None], closed, opened)))

        wanted = np.concatenate((desired, fingers), axis = 1)
        delta = wanted - targets
        delta[:, :3] = np.clip(delta[:, :3], -LIMITS[phase], LIMITS[phase])
        new = np.clip(targets + np.clip(delta / pick.scale, -1, 1) * pick.scale, pick.low, pick.high)
        new = np.where(np.abs(new - wanted) < 1e-10, wanted, new)          # land exactly, so that held targets repeat bit for bit
        targets = new

        arrived = MOVES[phase] & (np.abs(targets[:, :3] - desired).max(axis = 1) < 1e-10)
        waited = ~MOVES[phase] & (phase != DONE) & (age >= DWELL[phase])
        advance = arrived | waited
        phase, age = phase + advance, np.where(advance, 0, age)
        all_targets.append(targets.copy())

    all_phases.append(phase.copy())
    return np.stack(all_targets, axis = 1), np.stack(all_phases, axis = 1)


def first_row(phases, phase):
    """``(N, T + 1)`` phases -> per candidate the first row at or past ``phase`` (the last row if it never gets there)."""
    reached = phases >= phase
    return np.where(reached.any(axis = 1), reached.argmax(axis = 1), phases.shape[1] - 1)


def actions(targets, pick):
    """Targets ``(..., T + 1, 25)`` -> the normalised actions ``(..., T, 25)`` that produce them."""
    return np.clip(np.diff(targets, axis = -2) / pick.scale, -1, 1)


class HandPoints:
    """Commanded hand points: the 5 fingertip pads and 17 link centres (hand.py), with the
    hand placed at its actuator targets. The wrist only translates, so the points are those of the finger targets with
    the wrist at 0, shifted by the wrist target; forward kinematics runs once per distinct finger configuration."""

    def __init__(self, model, qids):
        self.model, self.data, self.qids = model, mujoco.MjData(model), qids       # its own MjData, used for kinematics only
        self.geoms = [model.geom(f'right_{finger}_elastomer').id for finger in FINGERS] + [model.geom(name).id for name in HAND_GEOMS] + [model.geom('right_pinky_MC').id]

    def __call__(self, targets):
        """``(..., 25)`` -> ``(..., 22, 3)``."""
        targets = np.asarray(targets, float)
        flat = targets.reshape(-1, 25)
        fingers, inverse = np.unique(flat[:, 3:].round(9), axis = 0, return_inverse = True)
        base = np.zeros((len(fingers), len(self.geoms), 3))

        self.data.qpos[self.qids[:3]] = 0
        for i, row in enumerate(fingers):
            self.data.qpos[self.qids[3:]] = row
            mujoco.mj_kinematics(self.model, self.data)
            base[i] = self.data.geom_xpos[self.geoms]

        return (base[inverse.reshape(-1)] + flat[:, None, :3]).reshape(*targets.shape[:-1], len(self.geoms), 3)

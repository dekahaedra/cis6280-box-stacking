"""Receding-horizon replanning of the stacking script: CEM on the learned world model over offsets to the script's actions.

    every K steps (``config.every``):
        read the box poses (from the observer: the tracker)
        nominal     the script (primitive.script) from the current state, as actuator targets for the next H steps
                    (``config.horizon``). It is recomputed when the state asks for it:
                        the box moved before the fingers closed     -> the grasp waypoints follow it
                        the box is not in the hand (lift .. lower)  -> open, go up, and pick again (pick_context: grasp it again)
                        the box hangs over the target (align)       -> the placement from its tracked offset to the wrist (derive_place)
        search      CEM over offsets to the nominal targets: wrist x, y, z [m] and closure [-] at ``config.knots`` knots
                    spread over the horizon (linear in between, starting at the offset in force now), noise correlated
                    over the knots, first population centred on the previous solution shifted by K steps
        cost        mean over the predicted steps of: distance of the predicted box centre to where it should be [cm]
                    + tilt [10 deg], + a small penalty on the offsets. Where the box should be, by the script's phase:
                        before the lift     where it rests now
                        lift .. lower       it moves as the nominal wrist moves
                        release             at the target
        execute     the first K steps of the centre of the elites

The closure offset scales the script's own finger closing: fingers = open + c (closed - open) with
c = c_script(t) * (1 + offset), so an open hand stays open. Every candidate is integrated with the environment's
step limits, so what the world model sees is exactly what would be commanded.

The world model is not rolled out past 5 steps after the fingers have opened (it was not trained there), nor while
the script only moves the open hand above the boxes (clear, approach): then the script runs as it is.
"""
import time

import numpy as np
import torch

from .predictor import tilt_deg as tilt_deg_rot6d
from .primitive import ALIGN, DONE, HIGH, LOW, PHASES, RETREAT, STD, HandPoints, derive_place, pick_context, script, tilt_deg

CONTEXT = 10            # poses the world model starts from
AFTER_RELEASE = 5       # predicted steps kept after the fingers have opened
HORIZON = 1795          # control steps of a course episode
LIFT, LOWER, RELEASE, SETTLE = (PHASES.index(name) for name in ('lift', 'lower', 'release', 'settle'))
C_MAX = 1.7             # largest closure in the hand-point table
HELD = .06              # the box is in the hand while its offset to the wrist target stays within this of the offset at the grasp [m] (a firm grasp sags 3 cm under the load)


class ClosureHand:
    """Hand points of the one-parameter family of finger targets clip(open + c (closed - open)), wrist at 0:
    forward kinematics once on a grid of c, linear interpolation in between (checked against HandPoints in ``error``)."""

    def __init__(self, hand_points, pick, step = .0025):
        self.open, self.span, self.low, self.high = pick.open, pick.closed - pick.open, pick.low[3:], pick.high[3:]
        self.step, self.hand_points = step, hand_points
        free = (np.minimum(self.open, self.open + C_MAX * self.span) >= self.low) & (np.maximum(self.open, self.open + C_MAX * self.span) <= self.high)
        self.joint = int(np.argmax(np.abs(self.span) * free))          # a joint that never reaches its limit: its target gives c
        assert free[self.joint]
        grid = np.arange(0, C_MAX + step / 2, step)
        self.table = hand_points(np.concatenate((np.zeros((len(grid), 3)), self.fingers(grid)), axis = 1))        # (G, 22, 3)
        self.rate = float((pick.scale[3:] / np.abs(self.span).clip(1e-9)).min()) * .999         # closure change per step every joint can follow

    def fingers(self, c):
        """c (...,) -> finger targets (..., 22)."""
        return np.clip(self.open + np.asarray(c)[..., None] * self.span, self.low, self.high)

    def closure(self, fingers):
        """Finger targets (..., 22) -> ``(c, on)``: their closure, and whether they lie in the family at all."""
        c = np.clip((fingers[..., self.joint] - self.open[self.joint]) / self.span[self.joint], 0, C_MAX)
        return c, np.abs(self.fingers(c) - fingers).max(axis = -1) < 1e-7

    def points(self, c, wrist):
        """c (...,), wrist (..., 3) -> hand points (..., 22, 3)."""
        x = np.clip(np.asarray(c) / self.step, 0, len(self.table) - 1 - 1e-9)
        k = x.astype(int)
        w = (x - k)[..., None, None]
        return self.table[k] * (1 - w) + self.table[k + 1] * w + np.asarray(wrist)[..., None, :]

    def error(self, count = 200, seed = 0):
        """Largest distance to the exact hand points over random closures [m]."""
        c = np.random.default_rng(seed).uniform(0, C_MAX, count)
        exact = self.hand_points(np.concatenate((np.zeros((count, 3)), self.fingers(c)), axis = 1))
        return float(np.abs(self.points(c, np.zeros((count, 3))) - exact).max())


def episode(seed, config, world_model, env, observer, sample_seed = 0, probe = None):
    """One episode of the method.

    env         what the planner commands: the robot's constants (model, limits, action scale, goal zone), ``targets`` and ``step(action)``.
                In the agent this is a stand-in without physics (agent.Shadow): the planner never holds the real environment.
    observer    where the box poses and sizes come from: ``reset(env)`` and ``step(env)`` -> poses (O, 7), and ``lengths`` (O, 3)
    probe       development only, never set by the agent: an object that scores and records episodes of a real environment"""
    hand_points = HandPoints(env.model, env.qids)
    H, K, knots = config.horizon, config.every, config.knots
    rng = np.random.default_rng(seed + 1_000_000 * sample_seed)
    scale, low, high = env.action_scale.copy(), env.low.copy(), env.high.copy()

    std = np.r_[STD[:3], config.closure_std] * config.std_scale          # (4,) sampling width of the offsets, per replan
    sample = std * np.r_[1., 1., 1., 1.] if config.search_wrist else std * np.r_[0., 0., 0., 1.]
    o_low, o_high = LOW - np.r_[0, 0, 0, config.closure], HIGH - np.r_[0, 0, 0, config.closure]      # the round 3 bounds, as offsets
    if config.reference != 'nominal':           # ... with the wrist height symmetric (round 3: -1 .. +3 cm; elites of a flat cost drift to the middle of the bounds)
        o_high[2] = -o_low[2]
    knot_rows = H * np.arange(1, knots + 1) / knots
    weights = np.stack([np.interp(np.arange(H + 1), np.r_[0, knot_rows], np.eye(knots + 1)[k]) for k in range(knots + 1)], axis = 1)        # (H + 1, knots + 1): offset at every row from [offset now, knots]
    shifts = {n: np.stack([np.interp(np.minimum(np.r_[n, knot_rows + n], H), np.r_[0, knot_rows], np.eye(knots + 1)[k]) for k in range(knots + 1)], axis = 1)
              for n in range(1, K + 1)}         # the same solution seen n steps later: [offset now, knots] -> [offset now, knots]

    poses, targets_log, phases_log = [observer.reset(env)], [env.targets.copy()], []
    if probe is not None:
        probe.start(env)
    boxes, attempts = [], {}
    agent = [0.]
    record = dict(first = [], box = [], xyz = [], rot6d = [], cost = [], offset = [])       # one entry per search: for vis.py

    pick = hand = None
    nominal = phases = None     # the script from here on: targets (T + 1, 25), phases (T + 1,); ``row`` = where we are in it
    row, placed, aborting, grasp_offset, grasp_closure = 0, False, False, None, None
    mean, now_offset = np.zeros((knots, 4)), np.zeros(4)        # the solution: offsets at the knots, and the offset in force now
    closure_now = 0.            # the closure in force, while the fingers are in the family
    searches, last_index, last_place = 0, None, None

    def step(action, phase):
        env.step(action)
        poses.append(observer.step(env))
        targets_log.append(env.targets.copy())
        phases_log.append(phase)
        if probe is not None:
            probe.step(env, len(poses) - 1, pick)

    def judge(outcome = None):
        final = poses[-1][pick.index]
        is_placed, lifted = probe.judge(pick) if probe is not None else (False, False)
        return dict(box = pick.index, outcome = outcome or ('placed' if is_placed else 'dropped' if lifted else 'not lifted'), step = len(poses) - 1,
                    xy_error_cm = float(np.linalg.norm(final[:2] - pick.goal) * 100), tilt_deg = tilt_deg(final[3:]),
                    height_error_cm = float(abs(final[2] - pick.target[2]) * 100),
                    closure = grasp_closure, grasp_offset_mm = None if grasp_offset is None else (np.asarray(grasp_wrist_offset) * 1000).round(1).tolist())

    def restart(start_phase, place = None, start = None):
        """The script again, from the nominal targets in force (or ``start``)."""
        nonlocal nominal, phases, row
        start = (nominal[row] if nominal is not None else env.targets) if start is None else start
        theta = np.r_[0., 0., 0., config.closure][None]
        nominal, phases = (a[0] for a in script(theta, pick, start, start_phase = start_phase, place = None if place is None else place[None]))
        row = 0

    def new_pick():
        """The next box by our own rule -> False if none is left."""
        nonlocal pick, hand, placed, aborting, grasp_offset, grasp_closure, mean, now_offset, last_index
        previous = last_index
        pick = pick_context(env, attempts, config.max_attempts, poses[-1], observer.lengths)
        if pick is None:
            return False
        last_index = pick.index
        attempts[pick.index] = attempts.get(pick.index, 0) + 1
        placed, aborting, grasp_offset, grasp_closure = False, False, None, None
        if probe is not None:
            probe.new_pick(pick)
        if hand is None:
            hand = ClosureHand(hand_points, pick)
        if pick.index != previous:                  # a new box is a new problem: the search starts from the script again
            mean = np.zeros((knots, 4))
            now_offset = np.zeros(4)
            if config.carry:                        # ... except the closure, if it is carried through the episode
                mean[:, 3] = now_offset[3] = carried[0]
        if config.explore > 0:                      # data collection: every attempt gets a random grasp offset and closure, held for the whole pick
            now_offset = np.clip(np.r_[STD[:3] * rng.standard_normal(3), rng.uniform(-.3, .6)] * config.explore, o_low, o_high)
            mean = np.tile(now_offset, (knots, 1))
            explore_base[:] = now_offset
        restart(0)
        return True

    carried = [0.]              # closure offset of the last grasp that held (config.carry)
    explore_base = np.zeros(4)
    grasp_wrist_offset = np.zeros(3)

    def build(solution, c_script, rows):
        """Offsets at the knots (N, knots, 4) -> the targets they command: wrist (N, H + 1, 3) and closure (N, H + 1)."""
        n = len(solution)
        offsets = np.einsum('tk,nkd->ntd', weights, np.concatenate((np.broadcast_to(now_offset, (n, 1, 4)), solution), axis = 1))
        wrist, c = np.empty((n, H + 1, 3)), np.empty((n, H + 1))
        wrist[:, 0], c[:, 0] = env.targets[:3], closure_now
        for t in range(1, H + 1):
            wanted = np.clip(nominal[rows[t], :3] + offsets[:, t, :3], low[:3], high[:3])
            wrist[:, t] = wrist[:, t - 1] + np.clip(wanted - wrist[:, t - 1], -scale[:3], scale[:3])
            wanted = np.clip(c_script[t] * (1 + offsets[:, t, 3]), 0, C_MAX)
            c[:, t] = c[:, t - 1] + np.clip(wanted - c[:, t - 1], -hand.rate, hand.rate)
        return wrist, c

    def search(c_script, rows, steps):
        """CEM on the world model over the next ``steps`` rows -> the new solution (knots, 4)."""
        nonlocal searches
        box = poses[-1][pick.index, :3]
        slots = [pick.index, *(i for i in range(len(pick.lengths)) if i != pick.index)]
        context = min(CONTEXT, len(poses))
        history = np.stack(poses[-context:])[:, slots]
        prev = poses[-context - 1][slots] if len(poses) > context else poses[0][slots]
        hand_history = hand_points(np.stack(targets_log[-context:]))

        # where the box should be at rows 1 .. steps
        ph = phases[rows[1:steps + 1]]
        wrist_nominal = nominal[rows[:steps + 1], :3]
        base = int(np.argmax(phases[rows[:steps + 1]] >= LIFT)) if (phases[rows[:steps + 1]] >= LIFT).any() else 0
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype = torch.float32, device = world_model.device)
        before, after = tensor(ph < LIFT)[:, None] > 0, tensor(ph >= RELEASE)[:, None] > 0
        rest, target = tensor(box), tensor(pick.target)

        def reference(wrist):
            """Wrist targets of the candidates (N, H + 1, 3) -> where each one's box should be at rows 1 .. steps, (N, steps, 3)."""
            if config.reference == 'nominal':       # the first version: the box follows the script's wrist, whatever the candidate's hand does
                moved = np.broadcast_to(wrist_nominal[1:] - wrist_nominal[base], (len(wrist), steps, 3))
            else:                                   # the box moves with the candidate's own hand from the start of the lift
                moved = wrist[:, 1:steps + 1] - wrist[:, base, None]
            return torch.where(before, rest, torch.where(after, target, rest + tensor(moved)))

        centre, width = mean.copy(), sample.copy()
        for iteration in range(config.iterations):
            noise = rng.standard_normal((config.candidates, knots, 4))
            noise = np.sqrt(config.correlation) * rng.standard_normal((config.candidates, 1, 4)) + np.sqrt(1 - config.correlation) * noise
            solution = np.clip(centre + width * noise, o_low, o_high)
            solution[0] = centre
            wrist, c = build(solution, c_script, rows)
            points = np.concatenate((np.broadcast_to(hand_history, (len(solution), *hand_history.shape)), hand.points(c[:, 1:steps + 1], wrist[:, 1:steps + 1])), axis = 1)
            xyz, rot6d = world_model.rollout(history, prev, points, pick.lengths[slots])
            ref = reference(wrist)
            cost = ((xyz - ref).norm(dim = -1) * 100 + config.w_tilt * tilt_deg_rot6d(rot6d) / 10).mean(dim = 1).cpu().numpy()
            cost = cost + config.w_offset * ((solution / std) ** 2).mean(axis = (1, 2))
            assert np.isfinite(cost).all(), f'NaN cost at step {len(poses) - 1}, scene {seed}'

            order = np.argsort(cost)
            elites = solution[order[:max(4, int(config.elite * len(solution)))]]
            centre, width = elites.mean(axis = 0), np.maximum(elites.std(axis = 0), .05 * sample)

        best = int(order[0])
        record['first'].append(len(poses)); record['box'].append(pick.index); record['cost'].append(float(cost[best]))
        pad = np.full((H, 6), np.nan, np.float32)
        pad[:steps, :] = rot6d[best].cpu().numpy()
        record['rot6d'].append(pad.copy())
        pad = np.full((H, 3), np.nan, np.float32)
        pad[:steps] = xyz[best].cpu().numpy()
        record['xyz'].append(pad)
        searches += 1
        return np.clip(centre, o_low, o_high)

    while len(poses) - 1 < HORIZON:
        tic = time.time()
        if pick is None and not new_pick():
            agent[0] += time.time() - tic
            break

        # the script from the current state
        phase = int(phases[row])
        box = poses[-1][pick.index]
        if not aborting:
            if phase <= 2 and np.linalg.norm(box[:3] - pick.source) > .001:         # the box is not where the grasp was planned: plan the grasp where it is
                index = pick.index
                attempts[index] -= 1
                moved = np.linalg.norm(box[:3] - pick.source)
                start = nominal[row]
                if not new_pick():
                    agent[0] += time.time() - tic
                    break
                restart(phase if pick.index == index and moved < .02 else min(phase, 1), start = start)
            elif LIFT <= phase <= LOWER and grasp_offset is not None and np.linalg.norm(box[:3] - env.targets[:3] - grasp_offset) > HELD:
                aborting = True                                                     # the box is not in the hand: open here, go up, pick again
                restart(RELEASE, place = nominal[row, :3].copy())
                stop = int(np.argmax(phases >= SETTLE)) if (phases >= SETTLE).any() else len(phases) - 1
                nominal, phases = nominal[:stop + 1], phases[:stop + 1]
            elif phase == ALIGN:                                                    # the box hangs over the target: the placement from its tracked offset
                place = derive_place(box[None, :3], nominal[row, None, :3], pick)[0]        # for the nominal wrist: the offsets in force ride on top
                if not placed or np.linalg.norm(place - last_place) > .0005:
                    restart(ALIGN, place = place)
                    last_place = place
                placed = True

        rows = np.minimum(row + np.arange(H + 1), len(nominal) - 1)
        c_script, on = hand.closure(nominal[rows, 3:])
        closure_here, on_now = hand.closure(env.targets[3:])
        if on_now:
            closure_now = float(closure_here)

        if not (on.all() and on_now):           # the fingers are not in the closure family yet (the first steps of an episode): the script as it is
            plan = nominal[rows[:K + 1]].copy()
            plan[:, :3] += env.targets[:3] - nominal[row, :3]
            closures = None
        else:
            released = np.flatnonzero(phases >= RETREAT)
            steps = min(H, (released[0] + AFTER_RELEASE if len(released) else len(phases) - 1) - row)
            if config.iterations > 0 and not aborting and steps >= 2 and phases[rows].max() >= 2:
                mean = search(c_script, rows, steps)
            if config.explore >= 2 and not aborting:        # data collection: the offsets also wander about the attempt's own, as the candidates of a search do
                noise = np.sqrt(config.correlation) * rng.standard_normal((1, 4)) + np.sqrt(1 - config.correlation) * rng.standard_normal((knots, 4))
                mean = np.clip(explore_base + std * noise, o_low, o_high)
            wrist, c = build(mean[None], c_script, rows)
            plan = np.concatenate((wrist[0], hand.fingers(c[0])), axis = 1)[:K + 1]
            closures = c[0]
        agent[0] += time.time() - tic

        taken = 0
        for t in range(1, K + 1):
            if len(poses) - 1 >= HORIZON or row >= len(nominal) - 1:
                break
            if phases[row] == ALIGN and not placed and not aborting:      # on reaching the align phase: read the box offset now, as the script always did
                break
            tic = time.time()
            action = np.clip((plan[t] - env.targets) / scale, -1, 1)
            agent[0] += time.time() - tic
            step(action, int(phases[row]))
            assert np.abs(env.targets - plan[t]).max() < 1e-6, f'the commanded targets left the plan: step {len(poses) - 1} phase {phases[row]} t {t} family {closures is not None} error {np.abs(env.targets - plan[t]).round(5)}'
            row += 1
            taken = t
            if closures is not None:
                closure_now = float(closures[t])
            if grasp_offset is None and phases[row] >= LIFT and not aborting:        # the fingers have closed: remember how the box sits in the hand
                grasp_offset = poses[-1][pick.index, :3] - env.targets[:3]
                grasp_closure, grasp_wrist_offset = closure_now, env.targets[:3] - nominal[row, :3]

        tic = time.time()
        if closures is not None and taken:      # the solution as seen ``taken`` steps later: the warm start of the next search
            both = shifts[taken] @ np.concatenate((now_offset[None], mean))
            now_offset, mean = both[0], both[1:]
        agent[0] += time.time() - tic

        if row >= len(nominal) - 1:             # this pick-and-place is over
            tic = time.time()
            boxes.append(judge('regrasp' if aborting else None))
            if config.carry and not aborting and boxes[-1]['outcome'] == 'placed' and grasp_closure is not None:
                carried[0] = float(np.clip(grasp_closure / config.closure - 1, o_low[3], o_high[3]))
            nominal, row, pick = nominal[row][None], 0, None
            agent[0] += time.time() - tic

    result = dict(seed = seed, steps = len(poses) - 1, boxes = boxes, agent_s = agent[0], searches = searches)
    if probe is not None:
        probe.finish(result, poses, targets_log, phases_log, record)
    return result

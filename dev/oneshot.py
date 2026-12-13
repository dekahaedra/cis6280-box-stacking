"""Open-loop baselines of Experiment A: one plan per box, made before the hand moves. DEVELOPMENT ONLY (reads simulator state).

    oneshot_script      the scripted pick-and-place as it is, for every box
    oneshot_cem         CEM over the script's 4 grasp numbers on world-model rollouts, once per box

The placement is derived from the offset of the held box to the commanded wrist, read from the simulator once the box
hangs over the target.
"""
import time
from dataclasses import dataclass

import numpy as np
import torch

from assignment.training.data.signals import row_lifted, structure, tower
from cube_pick.varied_boxes import VariedBoxEnv

from stack.predictor import tilt_deg
from stack.primitive import ALIGN, CLOSE, HIGH, LOW, RETREAT, STD, HandPoints, actions, derive_place, first_row, pick_context, script

CONTEXT = 10        # poses the world model starts from: its history length
AFTER_RELEASE = 5   # predicted steps kept after the fingers have opened
HORIZON = 1795      # control steps of a course episode: stacks reached later do not count


@dataclass
class Config:
    planner: str = 'cem'                    # cem | prior (the script's own grasp, no search)
    candidates: int = 256
    iterations: int = 4
    std_scale: float = 1.
    world_model: str = 'wm_stage2'
    w_tilt: float = 1.
    execute: str = 'best'                   # best (the best candidate seen) | mean (the centre of the last elites)
    closure: float = 1.                     # finger closing without search, and the centre of the CEM search
    closure_std: float = .15                # width of the CEM search over the closure


CONFIGS = dict(oneshot_script = Config(planner = 'prior'), oneshot_cem = Config(closure_std = .3, execute = 'mean'))


def placement_cost(xyz, rot6d, goal_xy, target_z, w_tilt = 1., w_move = 10., last = 10):
    """Predicted trajectories -> how far each ends from "upright, at rest, its centre at the goal (goal_xy, target_z)".

    xyz (B, H, 3), rot6d (B, H, 6); mean over the last ``last`` steps of
        distance to the goal in the plane [cm]  +  height error of the centre [cm]
        + w_tilt * tilt [10 deg]  +  w_move * motion [cm / step]

    Returns ``total (B,)`` and the four terms ``(B, 4)``, unweighted."""
    goal = torch.as_tensor(np.asarray(goal_xy), dtype = xyz.dtype, device = xyz.device)
    end, end_rot = xyz[:, -last:], rot6d[:, -last:]

    parts = torch.stack((
        (end[..., :2] - goal).norm(dim = -1).mean(dim = 1) * 100,
        (end[..., 2] - target_z).abs().mean(dim = 1) * 100,
        tilt_deg(end_rot).mean(dim = 1) / 10,
        (xyz[:, -last:] - xyz[:, -last - 1:-1]).norm(dim = -1).mean(dim = 1) * 100
    ), dim = 1)
    weights = torch.tensor([1., 1., w_tilt, w_move], dtype = xyz.dtype, device = xyz.device)
    return parts @ weights, parts


def cem(evaluate, mean, std, low, high, candidates = 256, iterations = 4, elite = 0.1, seed = 0, execute = 'best'):
    """Cross-entropy method over a box-bounded parameter vector.

    evaluate    theta (N, D) -> (costs (N,), extra): ``extra(i)`` returns whatever should be kept of candidate i
    mean, std   (D,) of the first population; a std of 0 freezes that parameter

    Every population holds the current mean as candidate 0. ``iterations = 0`` evaluates the mean alone (no search).
    Returns the best candidate seen, its cost, its ``extra``, and one dict per iteration (best / mean-candidate / population-mean cost)."""
    rng = np.random.default_rng(seed)
    mean, std = np.asarray(mean, float).copy(), np.asarray(std, float).copy()
    floor = 0.05 * std
    best, trace = (np.inf, None, None), []

    for _ in range(max(iterations, 1)):
        theta = np.clip(mean + std * rng.standard_normal((candidates if iterations > 0 else 1, len(mean))), low, high)
        theta[0] = np.clip(mean, low, high)
        costs, extra = evaluate(theta)

        i = int(costs.argmin())
        if costs[i] < best[0]:
            best = (float(costs[i]), theta[i].copy(), extra(i))
        trace.append(dict(best = float(costs[i]), at_mean = float(costs[0]), population = float(costs.mean())))

        elites = theta[np.argsort(costs)[:max(4, int(elite * len(theta)))]]
        mean, std = elites.mean(axis = 0), np.maximum(elites.std(axis = 0), floor)

    if execute == 'mean' and iterations > 0:       # the centre of the last elites: averages over the model's errors on single candidates
        theta = np.clip(mean, low, high)[None]
        costs, extra = evaluate(theta)
        best = (float(costs[0]), theta[0], extra(0))

    return best[1], best[0], best[2], trace


def quat_tilt_deg(quat):
    """Quaternion wxyz -> angle between the box's own z axis and the vertical, either way up [deg]."""
    return float(np.degrees(np.arccos(min(1., abs(1 - 2 * (quat[1] ** 2 + quat[2] ** 2))))))



def episode(seed, config, world_model, folder, sample_seed = 0):
    env = VariedBoxEnv(seed = seed, resolution = 64, time_limit = 180.)
    hand_points = HandPoints(env.model, env.qids)
    lengths_all = np.array([o.size for o in env.config.objects])
    zone, half = (env.config.goal_x, env.config.goal_y), env.config.goal_half_width
    pick = slots = None         # the current pick-and-place, and the box order that puts its box first (the one the world model predicts)

    poses, targets_log, phases_log = [env.privileged()['object_pose'].copy()], [env.targets.copy()], []
    lifted, plan_seconds, plans, peak, boxes = False, 0., [], 0, []
    agent = [0.]        # seconds spent deciding (everything but stepping the simulator): what the course's evaluate.py times as agent_s

    def step(action, phase):
        nonlocal lifted, peak
        env.step(action)
        poses.append(env.history[-1]['object_pose'].copy())
        targets_log.append(env.targets.copy())
        phases_log.append(phase)
        if len(poses) - 1 <= HORIZON:
            peak = max(peak, int(tower(env.history[-1], zone, half)[0].sum()))         # the course's count
        if pick is not None:
            lifted |= bool(row_lifted(env.history[-1])[pick.index])

    def plan(mean):
        """Choose the grasp from the current simulator state (the box at rest) -> ``(theta, targets, phases, held)``:
        the chosen candidate's script and the row at which its box hangs over the target."""
        nonlocal plan_seconds
        start = time.time()
        now = len(poses) - 1
        start_targets = env.targets.copy()
        lengths, history_pose = pick.lengths[slots], poses[-1][slots]

        def evaluate(theta):
            rows = np.arange(len(theta))
            targets, phases = script(theta, pick, start_targets)
            held = first_row(phases, ALIGN)

            # nothing touches the box before the fingers close: the rollout starts 10 steps before the earliest closing
            first = max(int(first_row(phases, CLOSE).min()) - 10, 0)
            context = min(CONTEXT, first + 1)
            history = np.stack([history_pose] * context)

            def rollout(targets, until):
                """World-model poses of the box at rows ``first + 1 ..`` up to the latest row in ``until`` (N,)."""
                hand = hand_points(targets[:, first + 1 - context:int(until.max()) + 1])
                return world_model.rollout(history, history_pose, hand, lengths)

            # A candidate is judged AFTER_RELEASE steps after its fingers have opened, and the rollout goes no further: the
            # training clips end 5 steps after the last contact, so the model has not seen a hand leave a released box.
            # (The placement is corrected later, at row held; the rollout assumes no shift in the hand.)
            ends = np.minimum(first_row(phases, RETREAT) + AFTER_RELEASE, phases.shape[1] - 1)
            xyz, rot6d = rollout(targets, ends)
            window = torch.as_tensor(ends - first - 1, device = xyz.device)[:, None] + torch.arange(-10, 1, device = xyz.device)
            index = torch.as_tensor(rows, device = xyz.device)[:, None]
            costs, parts = placement_cost(xyz[index, window], rot6d[index, window], pick.goal, pick.target[2], w_tilt = config.w_tilt)

            def extra(i):
                stop = ends[i] - first
                return dict(targets = targets[i], phases = phases[i], held = int(held[i]), first = now + first + 1, xyz = xyz[i, :stop].cpu().numpy(), rot6d = rot6d[i, :stop].cpu().numpy(), parts = parts[i].tolist())

            return costs.cpu().numpy(), extra

        theta, cost, chosen, trace = cem(evaluate, mean, np.r_[STD[:3], config.closure_std] * config.std_scale, LOW, HIGH, config.candidates, config.iterations if config.planner == 'cem' else 0,
                                         seed = seed + 1_000_000 * sample_seed + 7919 * len(plans), execute = config.execute)
        plan_seconds += time.time() - start
        plans.append(dict(step = now, box = pick.index, theta = theta.tolist(), cost = cost, cost_parts = chosen['parts'], trace = trace,
                          first = chosen['first'], xyz = chosen['xyz'], rot6d = chosen['rot6d']))
        return theta, chosen['targets'], chosen['phases'], chosen['held']

    def judge():
        """The box of the pick-and-place that just ended -> its outcome record."""
        row = env.history[-1]
        final = row['object_pose'][pick.index]
        placed = bool(structure(row, zone, half)[0][pick.index])
        return dict(box = pick.index, outcome = 'placed' if placed else 'dropped' if lifted else 'not lifted', step = len(poses) - 1,
                    xy_error_cm = float(np.linalg.norm(final[:2] - pick.goal) * 100), tilt_deg = quat_tilt_deg(final[3:]),
                    height_error_cm = float(abs(final[2] - pick.target[2]) * 100))

    attempts = {}
    while len(poses) - 1 < HORIZON:
        tic = time.time()
        pick, lifted = pick_context(env, attempts, 2, env.privileged()['object_pose'], lengths_all), False
        agent[0] += time.time() - tic
        if pick is None:
            break
        attempts[pick.index] = attempts.get(pick.index, 0) + 1
        slots = [pick.index, *(i for i in range(len(pick.lengths)) if i != pick.index)]
        mean = np.r_[0., 0., 0., config.closure]

        tic = time.time()
        if config.planner == 'prior':     # no world model at all
            theta = mean
            targets, phases = (a[0] for a in script(theta, pick, env.targets))
            held = int(first_row(phases[None], ALIGN)[0])
        else:
            theta, targets, phases, held = plan(mean)
        agent[0] += time.time() - tic

        t = 0
        while t < len(targets) - 1 and len(poses) - 1 < HORIZON:       # the course episode ends at 1795 steps, wherever the script is
            if t == held and phases[t] == ALIGN:        # the box hangs over the target: read its offset, derive the placement
                tic = time.time()
                offset = poses[-1][pick.index, :3] - env.targets[:3]
                if np.linalg.norm(offset - (pick.offset - theta[:3])) < .03:            # else the box is not in the hand: finish the script as it is
                    place = derive_place(poses[-1][pick.index, :3][None], env.targets[None, :3], pick)
                    targets, phases = (a[0] for a in script(theta, pick, env.targets, start_phase = ALIGN, place = place))
                    t = 0
                held = -1
                agent[0] += time.time() - tic
            assert np.abs(env.targets - targets[t]).max() < 1e-6, 'the simulator left the scripted targets'
            tic = time.time()
            action = actions(targets[t:t + 2], pick)[0]
            agent[0] += time.time() - tic
            step(action, int(phases[t]))
            t += 1
        boxes.append(judge())
        pick = None

    row = env.history[-1]
    result = dict(
        seed = seed, steps = len(poses) - 1,
        peak_boxes = peak, final_boxes = int(tower(row, zone, half)[0].sum()), final_height_cm = float(tower(row, zone, half)[1] * 100), boxes = boxes,
        plan_seconds = plan_seconds, agent_s = agent[0],
        plans = [{key: value for key, value in p.items() if key not in ('xyz', 'rot6d')} for p in plans],
    )
    if plans:       # how well the first plan's prediction matched what then happened
        last = min(plans[0]['first'] + len(plans[0]['xyz']) - 1, len(poses) - 1)       # the last predicted step: 5 steps after the release
        result.update(predicted_cost = plans[0]['cost'], wm_final_error_cm = float(np.linalg.norm(plans[0]['xyz'][last - plans[0]['first']] - poses[last][plans[0]['box'], :3]) * 100))

    arrays = dict(poses = np.stack(poses).astype(np.float32), targets = np.stack(targets_log), phases = np.array(phases_log, np.int8),
                  lengths = np.array([o.size for o in env.config.objects]), index = boxes[0]['box'] if boxes else 0, goal = np.array(zone), half = half)
    for i, p in enumerate(plans):
        arrays.update({f'plan{i}_first': p['first'], f'plan{i}_box': p['box'], f'plan{i}_xyz': p['xyz'], f'plan{i}_rot6d': p['rot6d']})
    np.savez_compressed(folder / f'{seed}.npz', **arrays)
    env.close()
    return result



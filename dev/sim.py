"""The development harness's access to the simulator. DEVELOPMENT ONLY: nothing under stack/ imports this file.

    Probe            scores and records an episode of a real environment (the planner calls it, see stack/replan.py)
    TrueObserver     box poses and sizes read from the simulator: the "ground-truth poses" rows of the report
    CameraObserver   box poses from the tracker, fed with frames rendered from the real environment; logs the truth to score the estimate
"""
import time

import numpy as np

from assignment.training.data.signals import row_lifted, structure, tower

from stack.tracker import Tracker

HORIZON = 1795          # control steps of a course episode: stacks reached later do not count
STRIDE = 5              # the course's agent gets a frame every 5 control steps
RESOLUTION = 128


class Probe:
    def __init__(self, env, folder = None):
        self.env, self.folder = env, folder
        self.zone, self.half = (env.config.goal_x, env.config.goal_y), env.config.goal_half_width
        self.peak, self.lifted, self.forces = 0, False, []

    def start(self, env):
        self.forces.append(env.privileged()['object_hand_normal_force'].sum(axis = -1))        # (4,) hand force on every box [N]

    def new_pick(self, pick):
        self.lifted = False

    def step(self, env, steps, pick):
        row = env.history[-1]
        self.forces.append(row['object_hand_normal_force'].sum(axis = -1))
        if steps <= HORIZON:
            self.peak = max(self.peak, int(tower(row, self.zone, self.half)[0].sum()))         # the course's count
        if pick is not None:
            self.lifted |= bool(row_lifted(row)[pick.index])

    def judge(self, pick):
        """-> (the box stands in the hands-free structure, it was lifted)."""
        state = self.env.history[-1] if self.env.history else None
        return (bool(structure(state, self.zone, self.half)[0][pick.index]) if state is not None else False), self.lifted

    def finish(self, result, poses, targets_log, phases_log, record):
        env, state = self.env, self.env.history[-1]
        result.update(peak_boxes = self.peak, final_boxes = int(tower(state, self.zone, self.half)[0].sum()),
                      final_height_cm = float(tower(state, self.zone, self.half)[1] * 100), plans = [])
        if self.folder is not None:
            boxes = result['boxes']
            arrays = dict(poses = np.stack(poses).astype(np.float32), targets = np.stack(targets_log), phases = np.array(phases_log, np.int8),
                          lengths = np.array([o.size for o in env.config.objects]), index = boxes[0]['box'] if boxes else 0, goal = np.array(self.zone), half = self.half,
                          force = np.stack(self.forces).astype(np.float32))
            if record['first']:
                arrays.update(replan_first = np.array(record['first']), replan_box = np.array(record['box']), replan_cost = np.array(record['cost'], np.float32),
                              replan_xyz = np.stack(record['xyz']), replan_rot6d = np.stack(record['rot6d']))
            np.savez_compressed(self.folder / f'{result["seed"]}.npz', **arrays)
        env.close()


class TrueObserver:
    def reset(self, env):
        self.lengths = np.array([o.size for o in env.config.objects])
        return env.privileged()['object_pose'].copy()

    def step(self, env):
        return env.history[-1]['object_pose'].copy()


class CameraObserver:
    """Between the simulator and the planner: hands the tracker what the agent may see, and logs the truth for scoring."""

    def __init__(self, world_model, mode, measure_every, seed):
        self.world_model, self.mode, self.every, self.seed = world_model, mode, measure_every, seed
        self.seconds, self.truth, self.failed = 0., [], None

    def reset(self, env):
        env.resolution = RESOLUTION
        frame = env.render()
        self.truth.append(env.privileged()['object_pose'].copy())       # for scoring the estimate only
        self.true_lengths = np.array([o.size for o in env.config.objects])
        tic = time.time()
        self.tracker = Tracker(env, self.world_model, self.mode, self.every, RESOLUTION, seed = self.seed)
        poses = self.tracker.reset(frame, env.targets)
        self.lengths = self.tracker.lengths
        self.seconds += time.time() - tic
        return poses

    def step(self, env):
        frame = env.render() if (self.tracker.steps + 1) % STRIDE == 0 else None
        self.truth.append(env.history[-1]['object_pose'].copy())
        tic = time.time()
        poses = self.tracker.step(env.targets, frame)
        self.seconds += time.time() - tic
        return poses

    def finish(self, folder, seed):
        """-> error statistics of the estimate against the truth."""
        log = self.tracker.log
        est, truth = np.stack(log['est']), np.stack(self.truth)
        error = np.linalg.norm(est[..., :3] - truth[..., :3], axis = -1) * 100                 # (T, O) cm
        moving = np.linalg.norm(np.diff(truth[..., :3], axis = 0, prepend = truth[:1, :, :3]), axis = -1) > 1e-4
        np.savez_compressed(folder / f'{seed}_track.npz', est = est, var = np.stack(log['var']), measured = np.stack(log['measured']),
                            iou = np.stack(log['iou']), prior = np.stack(log['prior']), prior_var = np.stack(log['prior_var']), contact = np.stack(log['contact']), truth = truth.astype(np.float32), lengths = self.lengths, true_lengths = self.true_lengths,
                            first_fit = self.tracker.first_fit)
        self.tracker.close()
        percentile = lambda a, q: float(np.percentile(a, q)) if a.size else None
        return dict(error_cm_median = percentile(error, 50), error_cm_p90 = percentile(error, 90), error_cm_max = float(error.max()),
                    error_moving_cm_median = percentile(error[moving], 50), error_moving_cm_p90 = percentile(error[moving], 90),
                    error_still_cm_median = percentile(error[~moving], 50), error_still_cm_p90 = percentile(error[~moving], 90),
                    size_error_mm_max = float(np.abs(self.lengths - self.true_lengths).max() * 1000),
                    measured_share = float(np.stack(log['measured'])[self.every::self.every].mean()), lost = int(self.tracker.lost.sum()),
                    tracker_s = self.seconds, tracker_parts_s = {k: round(v, 2) for k, v in self.tracker.seconds.items()})

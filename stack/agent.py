"""The method behind the course's agent interface (assignment/training/planning/evaluate.py).

    agent = FilterReplanAgent()
    agent.reset(episode_seed)               # the seed only seeds the random generators (CEM noise, silhouette fit)
    block = agent.step(frame)               # frame (128, 256, 3) uint8: front | side  ->  (5, 25) float32 actions in [-1, 1]

What the agent gets: the frames and the episode seed. Nothing else: it holds no environment, steps no physics, reads no
simulator state and builds no scene from the seed.

What it builds itself, once, the same for every scene (``Robot``): the MuJoCo MODEL of the hand on its stage with the two
cameras (compiled from the course's XML; never stepped: forward kinematics and the hand's silhouette only), the actuator
limits, the action scale, the open-hand finger targets the environment starts with, the height at which the wrist starts,
the goal position.

The one thing that differs between scenes: the wrist targets at the start. The environment parks the wrist over box 0,
whose place varies by +- 6 mm per scene. The agent measures it on the first frame: wrist xy = (centre of box 0 as fitted
on the first frame) - (the fixed offset wrist -> grasp point). From then on its targets are its own commands integrated
as the environment integrates them.

How: replan.episode is the single implementation of the method. It runs here in a worker thread against a stand-in
environment without physics (``Shadow``): its ``step(action)`` integrates the targets and collects the action; after every
5th action the block goes to the evaluator (``step`` returns) and the worker waits for the next frame, which the tracker
then gets. ``step`` blocks while the worker computes, so all of the agent's time is inside ``step``.
"""
import queue
import sys
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from . import replan
from .configs import CONFIGS
from .predictor import WorldModel
from .tracker import SLOTS, Tracker

STRIDE, RESOLUTION, ACTIONS = 5, 128, 25


class Robot:
    """The constants of the robot, the cameras and the task: the same for every scene."""

    def __init__(self):
        import json
        from cube_pick.mixed_stacking import MixedSceneConfig, MixedStackEnv
        from cube_pick.sharpa import ROOT, assets
        from cube_pick.varied_boxes import varied_box_scene
        from cube_pick.whole_hand import SharpaWholeHandEnv
        # The model is compiled from the course's XML of one arbitrary fixed scene (number 0), for every episode. Only the hand,
        # the stage and the cameras are used: the boxes, the table and the ground are hidden wherever it is drawn.
        self.model = mujoco.MjModel.from_xml_string(MixedStackEnv.build_xml(varied_box_scene(0)), assets())
        self.qids = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.action_scale = np.r_[np.full(3, .015), np.full(22, .15)]
        self.rotation = SharpaWholeHandEnv.rotation
        self.object_geoms = [self.model.geom(name).id for name in ('cube', 'object_1', 'object_2', 'object_3')]
        goal = MixedSceneConfig.__dataclass_fields__['goal_half_width'].default
        self.config = SimpleNamespace(goal_x = .16, goal_y = 0., goal_half_width = goal)
        self.open_fingers = np.array(json.loads((ROOT / 'assets/sharpa-size-grasps.json').read_text())['profiles'][1]['open'])
        self.wrist_offset = self.rotation @ SharpaWholeHandEnv.grasp_center         # wrist -> the point the environment parks over box 0
        self.start_height = .17 - self.wrist_offset[2]

    def start_targets(self, box_xy):
        """The targets the environment starts with, if box 0 stands at ``box_xy``."""
        return np.r_[np.asarray(box_xy, float) - self.wrist_offset[:2], self.start_height, self.open_fingers]


class _Stop(BaseException):
    """Raised in the worker when the episode is abandoned (the evaluator started the next one)."""


class Shadow:
    """What replan.episode and the tracker take from an environment, without the environment: constants, and our own commands."""
    history = ()

    def __init__(self, robot, agent):
        for name in ('model', 'qids', 'low', 'high', 'action_scale', 'rotation', 'object_geoms', 'config'):
            setattr(self, name, getattr(robot, name))
        self.agent, self.targets, self.frame, self.sent = agent, robot.start_targets(SLOTS[0]), None, []

    def step(self, action):
        action = np.asarray(action, np.float32)                       # as the evaluator's environment will get it
        self.targets = np.clip(self.targets + np.clip(action.astype(np.float64), -1, 1) * self.action_scale, self.low, self.high)
        self.sent.append(self.targets.copy())
        self.frame = self.agent._act(action)                               # the next frame after every 5th action, else None


class Observer:
    """Box poses for the planner: the tracker, fed by the evaluator's frames."""

    def __init__(self, agent):
        self.agent, self.tracker = agent, None

    def reset(self, env):
        agent = self.agent
        frame = agent._frame()
        self.tracker = Tracker(env, agent.world_model, 'filter', agent.measure_every, RESOLUTION, seed = agent.seed)
        # the wrist starts over box 0: fit the boxes with the hand drawn at the nominal start, read box 0
        self.tracker.reset(frame, env.targets)
        env.targets = agent.robot.start_targets(self.tracker.pos[0, :2])
        for values in self.tracker.log.values():
            values.clear()
        agent.start_xy, agent.start_targets = env.targets[:2].copy(), env.targets.copy()
        poses = self.tracker.reset(frame, env.targets)
        self.lengths = self.tracker.lengths
        return poses

    def step(self, env):
        return self.tracker.step(env.targets, env.frame)

    def close(self):
        if self.tracker is not None:
            self.tracker.close()


class FilterReplanAgent:
    def __init__(self, config = 'replan_h80_k20_i1_ft3', measure_every = 10, device = 'cuda', log = None, dump = None):
        """log: a file that gets one line per episode.  dump: a folder that gets <seed>.npz, the targets the agent believes it commanded."""
        torch.set_float32_matmul_precision('high')
        assert measure_every % STRIDE == 0
        self.config, self.measure_every = CONFIGS[config], measure_every
        self.world_model = WorldModel(self.config.world_model, device)
        self.robot = Robot()
        import os
        self.log, self.dump, self.shadow = log or os.environ.get('COURSE_AGENT_LOG'), dump or os.environ.get('COURSE_AGENT_DUMP'), None      # (paths in the evaluator's config would end up in its report's file name)
        self.thread, self.seed, self.episodes = None, 0, 0
        self.reset()

    # ------------------------------------------------------------------ the evaluator's side
    def reset(self, *args):
        """``reset(seed)`` or ``reset(goal_frames, init_frame, seed)``: the evaluator's two forms. Only the seed is used (the method needs no goal images)."""
        seed = args[-1] if args else None
        self._abandon()
        self.seed = 0 if seed is None else int(seed)
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.block, self.blocks, self.done, self.error, self.result, self.start_xy = [], 0, False, None, None, None
        self.thread = threading.Thread(target = self._run, daemon = True)
        self.thread.start()                                 # waits for the first frame

    def step(self, frame):
        frame = np.asarray(frame)
        assert frame.shape == (RESOLUTION, 2 * RESOLUTION, 3) and frame.dtype == np.uint8, (frame.shape, frame.dtype)
        self.blocks += 1
        if self.done:                                       # the method has finished (no box left to pick) or failed: hold still
            return np.zeros((STRIDE, ACTIONS), np.float32)
        self.inbox.put(np.stack((frame[:, :RESOLUTION], frame[:, RESOLUTION:])))
        block = self.outbox.get()
        if len(block) < STRIDE:                             # the worker ended inside a block
            self.done = True
            self.thread.join()
            self._note()
            block = block + [np.zeros(ACTIONS)] * (STRIDE - len(block))
        return np.stack(block).astype(np.float32)

    def _abandon(self):
        if self.thread is not None and self.thread.is_alive():
            self.inbox.put(None)
            self.thread.join()
        if self.thread is not None and not self.done and self.blocks:
            self._note()
        self.thread = None

    def _note(self):
        self.episodes += 1
        if self.error:
            print(f'[FilterReplanAgent] seed {self.seed}: FAILED after {self.blocks} blocks: {self.error}', file = sys.stderr, flush = True)
        if self.dump and self.shadow is not None and self.shadow.sent:
            Path(self.dump).mkdir(parents = True, exist_ok = True)
            np.savez_compressed(Path(self.dump) / f'{self.seed}.npz', start = self.shadow.sent[0] * 0 + self.start_targets, targets = np.stack(self.shadow.sent))
        if self.log:
            import json
            with open(self.log, 'a') as f:
                f.write(json.dumps(dict(seed = self.seed, blocks = self.blocks, finished = self.result is not None, error = self.error,
                                        start_xy = None if self.start_xy is None else self.start_xy.tolist(), result = self.result), default = float) + '\n')

    # ------------------------------------------------------------------ the worker's side
    def _frame(self):
        frame = self.inbox.get()
        if frame is None:
            raise _Stop
        return frame

    def _act(self, action):
        self.block.append(action)
        if len(self.block) < STRIDE:
            return None
        block, self.block = self.block, []
        self.outbox.put(block)
        return self._frame()

    def _run(self):
        observer, self.shadow = Observer(self), Shadow(self.robot, self)
        try:
            self.result = replan.episode(self.seed, self.config, self.world_model, self.shadow, observer)
        except _Stop:
            return
        except BaseException as error:                      # a defect (first frame without four boxes, NaN cost, ...): recorded; the hand then holds still
            self.error = f'{type(error).__name__}: {error} | {traceback.format_exc(limit = -3)}'
        finally:
            observer.close()
        self.outbox.put(self.block)                         # fewer than 5 actions: the signal that the worker is done

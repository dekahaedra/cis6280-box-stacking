"""Box poses from what the course's agent is given: the two camera images and our own commands. One Kalman filter per box.

    state       per box: centre xyz [m] with a variance per axis, orientation, side lengths (fitted once, then fixed)
    reset       box fit on the first frame (every object is a box standing on the table, found as the
                box whose silhouette best overlaps its colour blob in both cameras). Sizes are snapped to the task's sizes.
    predict     every control step. A box near the commanded hand moves as the learned world model says (from the filter's own
                last poses and the commanded hand points); any other box stays. The variance grows by Q (contact / at rest).
    measure     every ``measure_every`` steps, on a frame: silhouette fit of the pose (x, y, z, yaw; sizes fixed), searched
                within 3 sigma of the prediction. The hand (drawn from the commanded joint targets) and boxes of other
                colours may hide the box: their pixels do not count. Accepted if the overlap is good and enough of the box
                is seen; the measurement variance R grows as less of the box is seen.
    update      the Kalman update of the centre; a box at rest also takes the fitted yaw.
    recover     after ``LOST_AFTER`` rejected measurements: look for a blob of the box's colour that no box explains, and
                fit the box standing on the table there. If that fails the box is reported lying down, so the planner leaves it.

Not read: simulator state. Used: the robot's own MuJoCo model for forward kinematics and its silhouette (no physics), the
fixed camera calibration, and the task's box sizes (3 footprints, 2 heights).

Two boxes of a scene can share a colour (3 materials, 4 boxes), so a box is told from its colour twin by position.
"""
import time

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial.transform import Rotation

CAMERAS = ('front', 'side')
FOOTPRINTS, HEIGHTS = np.array([.050, .055, .060]), np.array([.055, .085])
SLOTS = np.array([(-.17, -.15), (-.17, .15), (-.34, -.15), (-.34, .15)])       # where the task puts box 0 .. 3 (+- 6 mm): only to number the boxes as the scene does
HUE_TOL = .06           # hue distance (of 1) within which a pixel has a box's colour
MIN_BLOB = 8            # px
MIN_HEIGHT = .03        # m; a flat coloured patch (the goal square) is not a box
OPEN = .02              # the hand can hold a box while its thumb pad is within the box's width + this of another fingertip pad [m]
VAR_FLOOR = .0015 ** 2  # the fit has a bias of this order (4 mm pixels): the variance does not go below it [m^2]
NEAR = .03            # a box is "in contact" while a commanded hand point is within this of its circumscribed sphere [m]
Q_REST, Q_CONTACT = .00005 ** 2, .002 ** 2      # variance added per control step [m^2]
R0 = .002 ** 2          # measurement variance of a fully visible box [m^2]
IOU_MIN, VISIBLE_MIN = .6, 20       # a measurement counts if the silhouettes overlap this well and this many px of the box can be seen
LOST_AFTER = 3
SIGMA_LOW, SIGMA_HIGH = .002, .025  # the pose search is this wide at least / at most [m]
LYING = np.array([np.sqrt(.5), np.sqrt(.5), 0., 0.])        # quaternion of a box on its side


def hue_of(rgb):
    """uint8 (..., 3) -> hue in [0, 1)."""
    c = rgb.astype(np.float32)
    mx, mn = c.max(-1), c.min(-1)
    span = np.maximum(mx - mn, 1e-6)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hue = np.where(mx == r, (g - b) / span, np.where(mx == g, 2 + (b - r) / span, 4 + (r - g) / span))
    return (hue / 6) % 1


def hue_dist(a, b):
    d = np.abs(a - b) % 1
    return np.minimum(d, 1 - d)


def circular_mean(hue):
    return float(np.angle(np.exp(2j * np.pi * hue).mean()) / (2 * np.pi) % 1)


def upright(yaw):
    return np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])


def yaw_of(quat):
    w, x, y, z = quat
    return float((np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def rot6d_to_quat(rot6d):
    a, b = rot6d[:3] / np.linalg.norm(rot6d[:3]), rot6d[3:]
    b = b - a * (a @ b)
    b /= np.linalg.norm(b)
    q = Rotation.from_matrix(np.stack((a, b, np.cross(a, b)), axis = 1)).as_quat()
    return np.r_[q[3], q[:3]]


class Tracker:
    def __init__(self, env, world_model, mode = 'filter', measure_every = 10, resolution = 128, crop = 64, seed = 0, device = 'cuda'):
        """env: only its robot model (kinematics, silhouette) and camera calibration are used.
        mode: filter | vision (no world model: a box stays where it was last seen) | model (no measurements after the first frame)."""
        self.world_model, self.mode, self.every, self.res, self.crop, self.device = world_model, mode, measure_every, resolution, crop, device
        self.model, self.qids = env.model, env.qids
        self.data = mujoco.MjData(env.model)            # our own: the simulation's state is never touched or read
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height = resolution, width = resolution)
        self.hand_geoms = np.ones(self.model.ngeom, bool)
        self.hand_geoms[[self.model.geom('table').id, self.model.geom('ground').id, *env.object_geoms]] = False
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.option.geomgroup[5] = 0

        ids = [self.model.camera(name).id for name in CAMERAS]
        self.cam_R = np.stack([self.data.cam_xmat[i].reshape(3, 3) for i in ids])       # world from camera; the camera looks along its -z
        self.cam_t = np.stack([self.data.cam_xpos[i] for i in ids])
        self.focal = .5 * resolution / np.tan(np.deg2rad(self.model.cam_fovy[ids[0]]) / 2)
        r, c = np.meshgrid(np.arange(resolution), np.arange(resolution), indexing = 'ij')
        d = np.stack([(c - (resolution - 1) / 2) / self.focal, ((resolution - 1) / 2 - r) / self.focal, -np.ones(r.shape)], axis = -1)
        d = np.einsum('cij,hwj->chwi', self.cam_R, d)
        self.dirs_np = d / np.linalg.norm(d, axis = -1, keepdims = True)                # (C, H, W, 3) ray of every pixel
        self.dirs = torch.tensor(self.dirs_np, dtype = torch.float32, device = device)
        self.origin = torch.tensor(self.cam_t, dtype = torch.float32, device = device)
        self.generator = torch.Generator(device).manual_seed(seed)

        from .primitive import HandPoints
        self.hand_points = HandPoints(env.model, env.qids)
        self.pending, self.pending_box = 0, -1         # control steps of the held box not yet predicted by the world model
        self.seconds = {"predict": 0., "world model": 0., "measure": 0., "hand mask": 0., "fit": 0.}
        self.log = dict(est = [], var = [], measured = [], iou = [], prior = [], prior_var = [], contact = [])

    def close(self):
        self.renderer.close()

    # ------------------------------------------------------------------ images
    def project(self, points):
        """World points (N, 3) -> pixel (row, col) per camera (C, N, 2)."""
        pc = np.einsum('cnj,cji->cni', points[None] - self.cam_t[:, None], self.cam_R)
        z = -pc[..., 2]
        return np.stack(((self.res - 1) / 2 - self.focal * pc[..., 1] / z, self.focal * pc[..., 0] / z + (self.res - 1) / 2), axis = -1)

    def hand_mask(self, targets):
        """The hand's silhouette at its commanded joint targets, per camera (C, H, W), grown by 1 px."""
        self.data.qpos[self.qids] = targets
        mujoco.mj_forward(self.model, self.data)
        group = self.model.geom_group.copy()
        self.model.geom_group[~self.hand_geoms & (group != 3)] = 5         # only the hand is drawn
        self.renderer.enable_segmentation_rendering()
        masks = []
        for name in CAMERAS:
            self.renderer.update_scene(self.data, camera = name, scene_option = self.option)
            seg = self.renderer.render()
            masks.append((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & self.hand_geoms[np.clip(seg[..., 0], 0, None)])
        self.renderer.disable_segmentation_rendering()
        self.model.geom_group[:] = group
        return ndimage.binary_dilation(np.stack(masks), structure = np.ones((1, 3, 3), bool))

    def segment(self, frame, hand):
        """Frame (C, H, W, 3) -> box-coloured pixels (saturated, bright, not the hand) and the hue image."""
        mx, mn = frame.max(-1).astype(np.int16), frame.min(-1).astype(np.int16)
        return (2 * (mx - mn) > mx) & (mx > .4 * 255) & ~hand, hue_of(frame)

    # ------------------------------------------------------------------ silhouettes
    def inside(self, states, d):
        """Box states (N, K, 7) = x, y, z, yaw, sx, sy, h and pixel rays (N, C, P, 3) -> the ray meets the box (N, C, K, P)."""
        x, y, z, yaw, sx, sy, h = (states[..., i][:, None, :] for i in range(7))        # (N, 1, K)
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        o = self.origin[None, :, None, :]                                               # (1, C, 1, 3)
        px, py, pz = o[..., 0] - x, o[..., 1] - y, o[..., 2] - z                        # (N, C, K)
        lo = (cs * px + sn * py, -sn * px + cs * py, pz)
        dx, dy, dz = (d[..., i][:, :, None, :] for i in range(3))                       # (N, C, 1, P)
        dl = (cs[..., None] * dx + sn[..., None] * dy, -sn[..., None] * dx + cs[..., None] * dy, dz.expand(-1, -1, states.shape[1], -1))
        near, far = None, None
        for l, dd, half in zip(lo, dl, (sx / 2, sy / 2, h / 2)):
            inv = 1 / torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
            t1, t2 = (-half - l)[..., None] * inv, (half - l)[..., None] * inv
            lo_t, hi_t = torch.minimum(t1, t2), torch.maximum(t1, t2)
            near, far = (lo_t, hi_t) if near is None else (torch.maximum(near, lo_t), torch.minimum(far, hi_t))
        return far > near

    def masks(self, states):
        """Box states (N, 7) -> their silhouettes in the full images (N, C, H, W)."""
        s = torch.as_tensor(np.asarray(states), dtype = torch.float32, device = self.device)[:, None]
        d = self.dirs.reshape(1, len(CAMERAS), -1, 3).expand(len(s), -1, -1, -1)
        return self.inside(s, d)[:, :, 0].reshape(len(s), len(CAMERAS), self.res, self.res)

    def fit(self, obs, valid, s0, sd, tie, iterations = 12, samples = 128, elite = 16):
        """CEM for the boxes whose silhouettes best overlap their observed pixels, all boxes and both cameras at once.

        obs, valid  (N, C, H, W) bool tensors: pixels that show the box / pixels that would show it if it were there
        s0, sd      (N, 7) start and search width (0 = fixed); the search stays within 3 sd of the start; sy follows sx
        tie         (N,) bool: the box stands on the table (z = h / 2)
        -> states (N, 7), overlap (N,), box pixels that can be seen (N,), box pixels in all (N,)"""
        n, S, C = len(s0), self.crop, len(CAMERAS)
        centre = self.project(np.asarray(s0)[:, :3])                                                    # (C, N, 2)
        first = np.clip(np.round(centre).astype(int) - S // 2, 0, self.res - S).transpose(1, 0, 2)       # (N, C, 2)
        first = torch.as_tensor(first, device = self.device)
        span = torch.arange(S, device = self.device)
        rr, cc = (first[..., 0, None] + span)[..., :, None], (first[..., 1, None] + span)[..., None, :]  # (N, C, S, 1), (N, C, 1, S)
        ci, ni = torch.arange(C, device = self.device)[None, :, None, None], torch.arange(n, device = self.device)[:, None, None, None]
        d = self.dirs[ci, rr, cc].reshape(n, C, S * S, 3)
        v = valid[ni, ci, rr, cc].reshape(n, C, 1, S * S)
        target = (obs[ni, ci, rr, cc].reshape(n, C, 1, S * S)) & v

        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype = torch.float32, device = self.device)
        start, width, tied = tensor(s0), tensor(sd), torch.as_tensor(np.asarray(tie), device = self.device)[:, None]
        low, high = (start - 3 * width)[:, None], (start + 3 * width)[:, None]
        mean, std, best, best_score, best_counts = start.clone(), width.clone(), start.clone(), None, None
        for _ in range(iterations):
            states = torch.clamp(mean[:, None] + std[:, None] * torch.randn((n, samples, 7), generator = self.generator, device = self.device), low, high)
            states[:, 0] = best
            states[..., 5] = states[..., 4]
            states[..., 2] = torch.where(tied, states[..., 6] / 2, states[..., 2])
            hit = self.inside(states, d)
            seen = hit & v
            score = (seen & target).sum(-1).sum(1) / (seen | target).sum(-1).sum(1).clamp(min = 1)       # (N, K)
            order = score.argsort(dim = 1, descending = True)[:, :elite]
            elites = torch.gather(states, 1, order[..., None].expand(-1, -1, 7))
            top = order[:, 0]
            rows = torch.arange(n, device = self.device)
            best, best_score = states[rows, top], score[rows, top]
            best_counts = (seen.sum(-1).sum(1)[rows, top], hit.sum(-1).sum(1)[rows, top])
            mean, std = elites.mean(1), torch.maximum(.5 * std + .5 * elites.std(1), .1 * width)
        return best.cpu().numpy().astype(float), best_score.cpu().numpy(), best_counts[0].cpu().numpy(), best_counts[1].cpu().numpy()

    # ------------------------------------------------------------------ first frame
    def blobs(self, boxy, hue):
        out = []
        for c in range(len(CAMERAS)):
            labels, count = ndimage.label(boxy[c])
            for i in range(1, count + 1):
                mask = labels == i
                if mask.sum() >= MIN_BLOB:
                    r, col = np.nonzero(mask)
                    out.append(dict(cam = c, mask = mask, hue = circular_mean(hue[c][mask]), centroid = (r.mean(), col.mean()), size = int(mask.sum())))
        return out

    def on_table(self, blob, height):
        """Where a box of this height stands if this blob's centroid shows its centre -> (x, y)."""
        d = self.dirs_np[blob['cam'], int(round(blob['centroid'][0])), int(round(blob['centroid'][1]))]
        return (self.cam_t[blob['cam']] + d * (height / 2 - self.cam_t[blob['cam'], 2]) / d[2])[:2]

    def reset(self, frame, targets):
        """First frame (C, H, W, 3) and the hand's joint targets (25,) -> poses (O, 7)."""
        hand = self.hand_mask(targets)
        boxy, hue = self.segment(frame, hand)
        boxy = ndimage.binary_opening(boxy, structure = np.ones((1, 3, 3), bool))
        blobs = self.blobs(boxy, hue)
        groups, used = [], set()
        for i, blob in enumerate(blobs):            # the same object in the other camera: same colour, nearest to where this one would show
            if blob['cam'] != 0:
                continue
            xy = self.on_table(blob, .07)
            shown = self.project(np.r_[xy, .035][None])[1, 0]
            partner = [(np.hypot(*(np.array(b['centroid']) - shown)), j) for j, b in enumerate(blobs)
                       if b['cam'] == 1 and j not in used and hue_dist(b['hue'], blob['hue']) < HUE_TOL]
            partner = [p for p in partner if p[0] < .15 * self.res]
            members = [blob]
            if partner:
                j = min(partner)[1]
                used.add(j)
                members.append(blobs[j])
            groups.append((xy, members))
        groups += [(self.on_table(b, .07), [b]) for j, b in enumerate(blobs) if b['cam'] == 1 and j not in used]

        obs = np.zeros((len(groups), *boxy.shape), bool)
        for g, (_, members) in enumerate(groups):
            for b in members:
                obs[g, b['cam']] = b['mask']
        valid = ~hand[None] & ~(boxy[None] & ~obs)
        s0 = np.array([[*xy, .0275, 0., .055, .055, .055] for xy, _ in groups])
        sd = np.tile([.02, .02, 0., np.deg2rad(15), .012, 0., .03], (len(groups), 1))
        states, iou, _, _ = self.fit(self.tensor(obs), self.tensor(valid), s0, sd, np.ones(len(groups), bool), iterations = 30, samples = 256, elite = 24)

        found = [g for g in range(len(groups)) if iou[g] >= IOU_MIN and states[g, 6] >= MIN_HEIGHT]
        boxes = []
        for slot in SLOTS:              # one box per start place (numbered as the scene numbers them): the best fit near it
            near = [g for g in found if np.linalg.norm(states[g, :2] - slot) < .03]
            if not near:
                raise RuntimeError(f'first frame: no box at start place {slot} (overlaps {iou.round(2)}, heights {states[:, 6].round(3)}, xy {states[:, :2].round(3).tolist()})')
            boxes.append(max(near, key = lambda g: iou[g]))
        self.first_fit = states[boxes].copy()

        n = len(boxes)
        footprint = np.clip(states[boxes, 4], FOOTPRINTS[0] - .002, FOOTPRINTS[-1] + .002)     # as fitted: at 4 mm per pixel, snapping to the 5 mm grid of footprints picks the neighbour too often
        height = HEIGHTS[np.abs(states[boxes, 6, None] - HEIGHTS).argmin(1)]
        self.lengths = np.stack((footprint, footprint, height), axis = 1)
        self.pos = np.c_[states[boxes, :2], height / 2]
        self.quat = np.stack([upright(states[g, 3]) for g in boxes])
        self.var = np.full((n, 3), R0)
        self.hue = np.array([circular_mean(np.concatenate([hue[b['cam']][b['mask']] for b in groups[g][1]])) for g in boxes])
        self.misses, self.lost = np.zeros(n, int), np.zeros(n, bool)
        self.history, self.targets, self.steps = [self.poses()], [np.asarray(targets, float).copy()], 0
        self.prior, self.prior_var, self.contact = self.pos.copy(), self.var.copy(), np.zeros(n, bool)
        self.record(np.zeros(n, bool), iou[boxes])
        return self.poses()

    def tensor(self, a):
        return torch.as_tensor(np.asarray(a), device = self.device)

    def poses(self):
        """(O, 7): centre and quaternion wxyz; a lost box is reported lying on its side."""
        quat = np.where(self.lost[:, None], LYING, self.quat)
        return np.concatenate((self.pos, quat), axis = 1)

    def record(self, measured, iou):
        self.log['est'].append(self.poses().astype(np.float32)); self.log['var'].append(self.var.astype(np.float32))
        self.log['measured'].append(measured.copy()); self.log['iou'].append(np.asarray(iou, np.float32))
        self.log['prior'].append(self.prior.astype(np.float32)); self.log['prior_var'].append(self.prior_var.astype(np.float32)); self.log['contact'].append(self.contact.copy())

    # ------------------------------------------------------------------ every control step
    def step(self, targets, frame = None):
        """After a control step: the joint targets now in force (25,), and the frame if the agent gets one -> poses (O, 7)."""
        self.steps += 1
        self.targets.append(np.asarray(targets, float).copy())
        tic = time.time()
        self.predict()
        self.seconds["predict"] += time.time() - tic
        self.prior, self.prior_var = self.pos.copy(), self.var.copy()          # the prediction, before any measurement: logged for the error plots
        measured, iou = np.zeros(len(self.pos), bool), np.full(len(self.pos), np.nan)
        if frame is not None and self.mode != 'model' and self.steps % self.every == 0:
            tic = time.time()
            measured, iou = self.measure(frame)
            self.seconds["measure"] += time.time() - tic
        self.history.append(self.poses())
        self.record(measured, iou)
        return self.poses()

    def predict(self):
        points = self.hand_points(self.targets[-1])                                                     # (22, 3)
        reach = np.linalg.norm(points[None] - self.pos[:, None], axis = -1).min(1) - np.linalg.norm(self.lengths, axis = 1) / 2
        near = (reach < NEAR) & ~self.lost
        self.var += np.where(near, Q_CONTACT, Q_REST)[:, None]
        # the world model moves one box: the one between the fingertips of a hand closed enough to hold it. Any other box
        # stays (the model was not trained on a hand leaving a released box, and drags it along)
        tips = points[:5]                                                                               # pads: thumb, index .. pinky
        grip = np.linalg.norm(tips[1:] - tips[0], axis = 1).min()
        between = np.linalg.norm((tips[0] + tips[1:].mean(0)) / 2 - self.pos, axis = 1)
        held = int(between.argmin())
        contact = self.contact = np.zeros(len(self.pos), bool)
        if near[held] and grip < self.lengths[held, 0] + OPEN and between[held] < np.linalg.norm(self.lengths[held]) / 2 + .01:
            contact[held] = True
        if self.mode == 'vision':
            return
        # One world-model call per step costs a whole context each time (about 36 ms). So between calls the held box rides
        # on the commanded wrist, and every self.every steps (and when the hand lets go) one rollout over the steps
        # since the last call replaces that guess, in the history too.
        i = held if contact[held] else -1
        if i != self.pending_box and self.pending:
            self.flush(current = False)
        if i >= 0:
            self.pos[i] += self.targets[-1][:3] - self.targets[-2][:3]
            self.pending_box, self.pending = i, self.pending + 1
            if self.pending >= self.every or self.steps % self.every == 0:
                self.flush(current = True)

    def flush(self, current):
        """World-model rollout of the held box over the pending steps. current: the last pending step is this one
        (not in the history yet); otherwise the box was let go at this step and all pending steps are in the history."""
        i, steps = self.pending_box, self.pending
        self.pending, self.pending_box = 0, -1
        last = self.steps if current else self.steps - 1                # the last step to predict
        base = last - steps                                             # the last step before the pending ones
        context = min(10, base + 1)
        history = np.stack(self.history[base - context + 1:base + 1])
        prev = self.history[max(base - context, 0)]
        hand = self.hand_points(np.stack(self.targets[base - context + 1:last + 1]))[None]             # (1, context + steps, 22, 3)
        slots = [i, *(j for j in range(len(self.pos)) if j != i)]
        tic = time.time()
        xyz, rot6d = self.world_model.rollout(history[:, slots], prev[slots], hand, self.lengths[slots])
        xyz, rot6d = xyz[0].cpu().numpy().astype(float), rot6d[0].cpu().numpy().astype(float)
        self.seconds["world model"] += time.time() - tic
        for k in range(steps):
            step = base + 1 + k
            if step < len(self.history):
                self.history[step][i] = np.r_[xyz[k], rot6d_to_quat(rot6d[k])]
        if current:
            self.pos[i], self.quat[i] = xyz[-1], rot6d_to_quat(rot6d[-1])
        else:                           # the box stays where the model had it when the hand let go
            self.pos[i], self.quat[i] = xyz[-1], rot6d_to_quat(rot6d[-1])

    def states(self):
        return np.c_[self.pos, [yaw_of(q) for q in self.quat], self.lengths[:, 0], self.lengths[:, 1], self.lengths[:, 2]]

    def measure(self, frame):
        n = len(self.pos)
        tic = time.time()
        hand = self.hand_mask(self.targets[-1])
        self.seconds["hand mask"] += time.time() - tic
        boxy, hue = self.segment(frame, hand)
        colour = boxy[None] & (hue_dist(hue[None], self.hue[:, None, None, None]) < HUE_TOL)            # (N, C, H, W) pixels of each box's colour
        twin = hue_dist(self.hue[:, None], self.hue[None]) < HUE_TOL
        np.fill_diagonal(twin, False)

        states = self.states()
        shown = self.masks(states)
        grown = F.max_pool2d(shown.float(), 3, stride = 1, padding = 1) > 0
        twins = torch.stack([grown[self.tensor(np.flatnonzero(twin[i] & ~self.lost))].any(0) for i in range(n)])     # where a colour twin is expected
        colour_t, hand_t, boxy_t = self.tensor(colour), self.tensor(hand), self.tensor(boxy)
        obs = colour_t & ~twins
        valid = ~hand_t[None] & ~(boxy_t[None] & ~colour_t) & ~twins

        sigma = np.clip(np.sqrt(self.var), SIGMA_LOW, SIGMA_HIGH)
        sd = np.c_[sigma, np.full(n, np.deg2rad(6)), np.zeros((n, 3))]
        tic = time.time()
        fitted, iou, seen, full = self.fit(obs, valid, states, sd, np.zeros(n, bool))
        self.seconds["fit"] += time.time() - tic

        points = self.hand_points(self.targets[-1])
        resting = np.linalg.norm(points[None] - self.pos[:, None], axis = -1).min(1) - np.linalg.norm(self.lengths, axis = 1) / 2 > NEAR
        measured = np.zeros(n, bool)
        for i in range(n):
            if self.lost[i]:
                continue
            if seen[i] < VISIBLE_MIN:               # hidden: no information either way
                continue
            if iou[i] < IOU_MIN:
                self.misses[i] += 1
                continue
            r = R0 * full[i] / seen[i]
            gain = self.var[i] / (self.var[i] + r)
            self.pos[i] += gain * (fitted[i, :3] - self.pos[i])
            self.var[i] = np.maximum(self.var[i] * (1 - gain), VAR_FLOOR)
            if resting[i]:
                self.quat[i] = upright(fitted[i, 3])
            self.misses[i], measured[i] = 0, True

        for i in np.flatnonzero((self.misses >= LOST_AFTER) | self.lost):
            measured[i] = self.recover(i, colour, hand, boxy, measured)
        return measured, iou

    def recover(self, i, colour, hand, boxy, measured):
        """Box i is not where the filter has it: look for pixels of its colour that no tracked box explains."""
        others = [j for j in range(len(self.pos)) if j != i and not self.lost[j]]
        explained = (F.max_pool2d(self.masks(self.states()[others]).float(), 5, stride = 1, padding = 2) > 0).any(0).cpu().numpy() if others else np.zeros_like(hand)
        free = colour[i] & ~explained
        blobs = self.blobs(free, np.zeros(free.shape))
        if not blobs:
            self.lost[i] = True
            return False
        # where it may stand: on the table where the largest blob shows it, or on top of any other box
        blob = max(blobs, key = lambda b: b['size'])
        height = self.lengths[i, 2]
        starts = [np.r_[self.on_table(blob, height), height / 2]] + [np.r_[self.pos[j, :2], self.pos[j, 2] + self.lengths[j, 2] / 2 + height / 2] for j in others]
        s0 = np.array([[*p, 0., self.lengths[i, 0], self.lengths[i, 1], height] for p in starts])
        sd = np.tile([.015, .015, .01, np.deg2rad(15), 0., 0., 0.], (len(s0), 1))
        sd[0, 2] = 0.
        tie = np.r_[True, np.zeros(len(others), bool)]
        obs = self.tensor(np.broadcast_to(free, (len(s0), *free.shape)).copy())
        valid = self.tensor(np.broadcast_to(~hand & ~(boxy & ~colour[i]) & ~explained, (len(s0), *free.shape)).copy())
        fitted, iou, seen, _ = self.fit(obs, valid, s0, sd, tie, iterations = 20)
        best = int(np.argmax(np.where(seen >= VISIBLE_MIN, iou, 0.)))
        if iou[best] < IOU_MIN or seen[best] < VISIBLE_MIN:
            self.lost[i] = True
            return False
        self.pos[i], self.quat[i], self.var[i] = fitted[best, :3], upright(fitted[best, 3]), .005 ** 2
        self.misses[i], self.lost[i] = 0, False
        return True

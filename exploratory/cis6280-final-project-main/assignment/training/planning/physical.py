"""Image-only physical candidate scoring using the frozen 59-D readout.

No simulator imports, seed-derived scene reconstruction, or privileged inputs.
The score is a bounded progress proxy, not the official metric/stability check.
"""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from experiments.physical_readout.readout import load_readout, PAIRS, CHECKPOINT_SHA, sha256


@dataclass(frozen=True)
class ScoreConfig:
    # Deliberately few tuneable terms. Validation pilots must establish utility.
    physics_weight: float = .5
    visual_slack: float = .5
    geometry_tolerance_m: float = .03
    zone_tolerance_m: float = .01
    height_weight: float = .15
    motion_weight: float = .05
    preservation_weight: float = .25
    tail_weight: float = .6
    tail_blocks: int = 4
    use_edge_geometry: bool = True
    use_release: bool = True

    def __post_init__(self):
        values = [v for v in asdict(self).values() if not isinstance(v, bool)]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('Score parameters must be finite and nonnegative')
        if (min(self.geometry_tolerance_m, self.zone_tolerance_m) <= 0 or self.tail_weight > 1
                or not isinstance(self.tail_blocks, int) or self.tail_blocks < 1):
            raise ValueError('Invalid geometry tolerance or trajectory weighting')


def closure(edges):
    """Four-node max-product path closure, with no sums over alternative paths.

    Values are confidence heuristics, not a joint probability distribution.
    The directed geometry filter prevents directed cycles. Undirected closure
    below joins multiple table roots that support a shared upper box.
    """
    eye = torch.eye(4, dtype=edges.dtype, device=edges.device)
    reach = torch.maximum(edges, eye)
    for k in range(4):
        reach = torch.maximum(reach, reach[..., :, k:k+1]*reach[..., k:k+1, :])
    return reach


class PhysicalScore(nn.Module):
    """Permutation-invariant soft largest connected table-rooted structure.

    Input is the readout's scaled coordinates plus *corrected* binary logits.
    Ground-contact outputs and hand-point outputs are deliberately unused.
    Roots require full predicted AABB zone containment, table support and
    release. Upper objects need supported connectivity; separate roots are not
    added as if they were a tower. Known task origin/zone are schema constants.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ScoreConfig()
        self.register_buffer('pair_i', torch.tensor([i for i, _ in PAIRS]))
        self.register_buffer('pair_j', torch.tensor([j for _, j in PAIRS]))

    def forward(self, output):
        if output.shape[-1] != 59:
            raise ValueError('Expected 59 structured outputs')
        cfg = self.config
        obj = output[..., 3:47].float().reshape(*output.shape[:-1], 4, 11)
        center, extent = obj[..., :3]*.1, obj[..., 3:6].clamp_min(0)*.1
        lower, upper = center-extent, center+extent
        contact = obj[..., 9].sigmoid()
        free = 1-contact if cfg.use_release else torch.ones_like(contact)
        # Soft full-footprint containment; only table roots need zone membership.
        margin = .085-center[..., :2].abs()-extent[..., :2]
        in_zone = (margin/cfg.zone_tolerance_m).sigmoid().prod(-1)
        on_plane = torch.exp(-lower[..., 2].abs()/cfg.geometry_tolerance_m)
        root = obj[..., 8].sigmoid()*in_zone*on_plane*free
        edge = torch.zeros(*output.shape[:-1], 4, 4, device=output.device, dtype=torch.float32)
        edge[..., self.pair_i, self.pair_j] = output[..., 47:59].float().sigmoid()
        # i is lower, j is upper. Strict height order makes cycles impossible.
        dz = center[..., None, :, 2]-center[..., :, None, 2]
        edge = edge*(dz > .005)
        if cfg.use_edge_geometry:
            overlap = extent[..., :, None, :2]+extent[..., None, :, :2] \
                      -(center[..., :, None, :2]-center[..., None, :, :2]).abs()
            overlap_confidence = ((overlap+cfg.geometry_tolerance_m)/(2*cfg.geometry_tolerance_m)).clamp(0, 1).prod(-1)
            gap = (upper[..., :, None, 2]-lower[..., None, :, 2]).abs()
            edge = edge*overlap_confidence*torch.exp(-gap/cfg.geometry_tolerance_m)
        edge = edge*free[..., :, None]*free[..., None, :]
        forward = closure(edge)
        membership = (root[..., :, None]*forward).amax(-2)
        linked = closure(torch.maximum(edge, edge.transpose(-1, -2)))
        # Both endpoints must be rooted. This includes bridge/multiple-support
        # cases without rewarding an unsupported lower object joined backwards.
        connected = torch.minimum(linked, torch.minimum(membership[..., :, None], membership[..., None, :]))
        count = connected.sum(-1)
        height = (connected*upper[..., None, :, 2].clamp(0, .4)).amax(-1)
        # Speeds are unreliable for rare fast motion: use only a bounded, weak
        # penalty on connected members, never punish transport of a held box.
        linear_ratio = obj[..., 6].clamp(0, math.log(3)).expm1()/2
        angular_ratio = obj[..., 7].clamp(0, math.log(3)).expm1()/2
        motion = (connected*torch.maximum(linear_ratio, angular_ratio)[..., None, :]).sum(-1)/count.clamp_min(1)
        quality = count+cfg.height_weight*height/.1-cfg.motion_weight*motion
        best = quality.argmax(-1, keepdim=True)
        selected = lambda value: value.gather(-1, best).squeeze(-1)
        return dict(quality=selected(quality), count=selected(count),
                    height_m=selected(height), motion=selected(motion))

    def rank(self, distance, gap, future, current):
        """Conservative reranking inside a visual-subgoal trust region.

        Distances are divided by the known visual-subgoal gap, not fitted using
        true candidate outcomes. Subtracting current quality doesn't affect
        candidate order; it expresses progress and supports preservation risk.
        """
        cfg = self.config
        if distance.ndim != 1 or future.ndim != 3 or future.shape[0] != len(distance):
            raise ValueError('Candidate/time dimensions differ')
        if not torch.isfinite(distance).all():
            raise FloatingPointError('Nonfinite world-model visual costs')
        visual = (distance-distance.min())/gap.float().clamp_min(1e-3)
        # Zero auxiliary weight must be exactly the baseline choice, without any
        # structured computation or head sensitivity.
        if cfg.physics_weight == 0:
            return visual, dict(visual=visual)
        q = self(future)['quality']
        q0 = self(current)['quality'].reshape(())
        terminal = q[:, -min(cfg.tail_blocks, q.shape[1]):].mean(-1)
        persistent = cfg.tail_weight*terminal+(1-cfg.tail_weight)*q.mean(-1)
        loss = (q0-q[:, :min(4, q.shape[1])].amin(-1)).clamp_min(0)
        progress = persistent-q0-cfg.preservation_weight*loss
        cost = visual-cfg.physics_weight*progress
        eligible = visual <= cfg.visual_slack
        cost = cost.masked_fill(~eligible | ~torch.isfinite(cost), torch.inf)
        # A nonfinite head must not make an unsafe undefined candidate choice.
        if not torch.isfinite(cost).any():
            cost = visual
        return cost, dict(visual=visual, physical_progress=progress, quality=q,
                          eligible=eligible, current_quality=q0)


class PhysicalPlanningAgent(GoalPlanningAgent):
    """Original proposals/dynamics/goal switching, new optional candidate score.

    ranking='first' is the N-candidate no-world-model-ranking ablation. It samples
    exactly the same proposal tensor shape but executes candidate zero, with no
    world-model rollout/head inference. ranking='latent' is an exact baseline
    implementation control; ranking='hybrid' adds the trained readout score.
    """
    def __init__(self, policy_path, device='cuda', readout_path=None, ranking='hybrid',
                 score=None, **kwargs):
        if ranking not in ('first', 'latent', 'hybrid'):
            raise ValueError('Unknown ranking mode')
        self.ranking = ranking
        self.score_config = ScoreConfig(**(score or {}))
        self.readout = None
        super().__init__(policy_path, device, **kwargs)
        self.policy.eval().requires_grad_(False)
        self.encoder.eval().requires_grad_(False)
        if ranking == 'hybrid' and self.score_config.physics_weight > 0:
            if readout_path is None:
                raise ValueError('Hybrid scoring requires the trained readout checkpoint')
            self.readout, ckpt = load_readout(readout_path, device)
            if ckpt['contract']['provenance']['checkpoint_sha256'] != CHECKPOINT_SHA:
                raise ValueError('Readout belongs to a different latent world model')
            wm_path = Path(kwargs.get('world_model') or self.info['encoder'])
            if sha256(wm_path) != CHECKPOINT_SHA:
                raise ValueError('Hybrid planner requires the released world model used by this readout')
            self.readout.eval().requires_grad_(False)
        self.physical_score = PhysicalScore(self.score_config).to(device)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.last_score = None
        self.selections = self.auxiliary_changes = 0

    @torch.inference_mode()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call reset(goal_frames, init_frame, seed) first')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate,
                                        self.n_steps, self.lag, self.generator)
            best = 0
            if n > 1 and self.ranking != 'first':
                past = self.executed[-(len(self.frames)-1):] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                real = torch.stack(self.frames)[None].expand(n, -1, -1)
                with self._autocast():
                    pred = self.encoder.rollout(real, self.encoder.action_encoder(acts), self.generate).float()
                distance = (pred[:, -1]-goal).square().sum(-1)
                self.last_distance = distance
                cost = distance
                if self.readout is not None:
                    with self._autocast():
                        # Real history is shared; true future observations never
                        # enter the imagined readout. Startup pads the first frame.
                        history = real[:, -2:]
                        future = self.readout.predict_sequence(pred, history)
                        current = self.readout.predict_sequence(real[:1])[0, -1]
                    cost, self.last_score = self.physical_score.rank(distance, self.gap[self.index], future, current)
                best = int(cost.argmin())
                self.selections += 1
                self.auxiliary_changes += int(best != int(distance.argmin()))
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        self.executed = self.executed[-max(1, ctx-1):]
        return block

"""32-candidate study variants of the existing physical planner.

Hybrid uses the original score unchanged. The two ablations reuse its physical
quality function; neither includes visual cost or visual eligibility filtering.
The original agent step, causal readout and action execution remain unchanged.
"""
import torch

from assignment.training.planning.physical import PhysicalPlanningAgent, PhysicalScore

VARIANTS = ('hybrid', 'physical_only', 'trajectory_only')


class AblationScore(PhysicalScore):
    def __init__(self, variant, config=None):
        if variant not in VARIANTS[1:]:
            raise ValueError('Expected physical_only or trajectory_only')
        super().__init__(config)
        self.variant = variant

    def rank(self, distance, gap, future, current):
        if distance.ndim != 1 or future.ndim != 3 or future.shape[0] != len(distance):
            raise ValueError('Candidate/time dimensions differ')
        q = self(future)['quality']
        info = dict(quality=q, variant=self.variant)
        if self.variant == 'physical_only':
            utility = q[:, -1]
            info['terminal_quality'] = utility
        else:
            cfg = self.config
            q0 = self(current)['quality'].reshape(())
            tail = q[:, -min(cfg.tail_blocks, q.shape[1]):].mean(-1)
            persistent = cfg.tail_weight*tail+(1-cfg.tail_weight)*q.mean(-1)
            loss = (q0-q[:, :min(4, q.shape[1])].amin(-1)).clamp_min(0)
            utility = persistent-q0-cfg.preservation_weight*loss
            info.update(physical_progress=utility, current_quality=q0)
        cost = -utility
        cost = cost.masked_fill(~torch.isfinite(cost), torch.inf)
        if not torch.isfinite(cost).any():
            raise FloatingPointError('All physical-only/trajectory-only candidate scores are nonfinite')
        return cost, info


class Candidate32Agent(PhysicalPlanningAgent):
    def __init__(self, *args, score_variant='hybrid', **kwargs):
        if score_variant not in VARIANTS:
            raise ValueError('Unknown 32-candidate score variant')
        if kwargs.get('candidates') != 32 or kwargs.get('ranking', 'hybrid') != 'hybrid':
            raise ValueError('This study fixes 32 candidates and the trained-head branch')
        super().__init__(*args, **kwargs)
        if self.readout is None:
            raise ValueError('Every study variant requires the trained physical head')
        self.score_variant = score_variant
        if score_variant != 'hybrid':
            self.physical_score = AblationScore(score_variant, self.score_config).to(self.device)

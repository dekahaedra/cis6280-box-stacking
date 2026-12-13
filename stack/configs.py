"""Planner settings by name. The submitted method is ``replan_h80_k20_i1_ft3``."""
from dataclasses import dataclass


@dataclass
class Config:
    world_model: str = 'wm_stage2'          # checkpoints/<name>.pt
    candidates: int = 256                   # per CEM iteration
    iterations: int = 4                     # 0: no search, the script is replanned as it is
    std_scale: float = 1.
    w_tilt: float = 1.
    closure: float = 1.                     # finger closing of the script, and the centre of the search
    closure_std: float = .15                # width of the search over the closure
    horizon: int = 20                       # steps predicted per search
    every: int = 5                          # steps executed per search
    knots: int = 3                          # offsets are searched at this many knots over the horizon
    correlation: float = .5                 # share of the noise variance common to all knots
    elite: float = .1
    w_offset: float = .1                    # cost of the mean squared offset, in sampling widths
    max_attempts: int = 3                   # picks tried per box
    carry: bool = False                     # start every box at the closure offset of the last grasp that held
    search_wrist: bool = True               # False: the wrist offsets stay 0, only the closure is searched
    reference: str = 'hand'                 # where a grasped box should be: moving with the candidate's own hand | 'nominal': with the script's wrist (the first version)
    explore: float = 0.                     # > 0: no search, a random grasp offset and closure per attempt


CONFIGS = dict(
    replan_none = Config(iterations = 0),                           # the script with regrasps, no search
    replan_explore = Config(iterations = 0, explore = 1.),          # a random candidate per attempt, no world model
    # replan_h<horizon>_k<steps executed>_i<iterations><tag>
    #   _s1 / (none) / _ft3     the world model after training stage 1 / 2 / 3
    #   _carry                  the closure of the last grasp that held starts the next box
    #   _c                      only the closure is searched (no wrist offsets)
    #   _w                      the closure is sampled twice as wide
    #   _v1                     the first cost version
    **{f'replan_h{h}_k{k}_i{i}{tag}': Config(horizon = h, every = k, iterations = i, **extra)
       for h in (10, 20, 40, 60, 80) for k in (1, 5, 10, 20, 40) if k <= h for i in (1, 2, 4)
       for tag, extra in (('', {}), ('_carry', dict(carry = True)), ('_c', dict(search_wrist = False)), ('_w', dict(closure_std = .3)), ('_v1', dict(reference = 'nominal')),
                          ('_s1', dict(world_model = 'wm_stage1')),
                          ('_ft3', dict(world_model = 'wm_stage3')), ('_ft3_carry', dict(world_model = 'wm_stage3', carry = True)),
                          ('_ft3_w', dict(world_model = 'wm_stage3', closure_std = .3)), ('_ft3_w_carry', dict(world_model = 'wm_stage3', closure_std = .3, carry = True)))},
)

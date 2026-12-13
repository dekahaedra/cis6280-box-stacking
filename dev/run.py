"""The development harness behind Experiments A and B. DEVELOPMENT ONLY: it reads simulator state to score episodes and,
with ``--state true``, to give the planner ground-truth box poses. The submitted agent (stack/) does neither.

    MUJOCO_GL=egl uv run python dev/run.py --config replan_h80_k20_i1_ft3 --state true --scenes 30

--config    a planner of stack/configs.py (closed loop), or oneshot_script / oneshot_cem (open loop, dev/oneshot.py)
--state     where the planner's box poses come from:
                true      the simulator
                filter    the tracker as submitted: world-model prediction + silhouette measurements
                vision    measurements only: between them a box stays where it was last seen
                model     the first frame, then the world model alone
--scenes    the first N of the 100 held-out dataset scenes (dev/heldout_seeds.json: validation-split scenes of the course
            dataset that the world model was not trained on), or with --course the first N benchmark scenes

Scores per episode, from the simulator's own signals:
    peak_boxes      the course's metric: most boxes in one hands-free tower in the goal zone, at any step up to 1795
    final_boxes     the same count at the last step
    agent_s         seconds spent deciding: everything but stepping the simulator and rendering the frame

Writes results/dev/<state>_<config><suffix>/episodes[_part].json, and one .npz per episode next to it.
"""
import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assignment.training.data.signals import scene_split       # noqa: E402
from cube_pick.varied_boxes import VariedBoxEnv                 # noqa: E402

from dev import oneshot                                         # noqa: E402
from dev.sim import CameraObserver, Probe, TrueObserver, STRIDE # noqa: E402
from stack import replan                                        # noqa: E402
from stack.configs import CONFIGS                               # noqa: E402
from stack.predictor import WorldModel                          # noqa: E402


def heldout_seeds(count):
    return json.loads((ROOT / 'dev/heldout_seeds.json').read_text())[:count]


def course_seeds(count, start = 100000):
    """The course's benchmark scenes, as its evaluate.py picks them: the first ``count`` val scene seeds from 100000 on."""
    seeds, seed = [], start
    while len(seeds) < count:
        if scene_split(seed) == 'val':
            seeds.append(seed)
        seed += 1
    return seeds


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default = 'replan_h80_k20_i1_ft3', choices = [*oneshot.CONFIGS, *CONFIGS])
    parser.add_argument('--state', default = 'true', choices = ['true', 'filter', 'vision', 'model'])
    parser.add_argument('--measure-every', type = int, default = 10, help = 'control steps between measurements (a multiple of 5)')
    parser.add_argument('--scenes', type = int, default = 30)
    parser.add_argument('--course', action = 'store_true', help = 'the course benchmark scenes instead of the held-out dataset scenes')
    parser.add_argument('--part', default = '0/1', help = 'i/n: run every n-th scene starting at the i-th; writes episodes_i.json')
    parser.add_argument('--sample-seed', type = int, default = 0, help = 'seeds the CEM sampler as the course seeds its policy: scene seed + 1e6 * this')
    parser.add_argument('--suffix', default = '')
    parser.add_argument('--out', type = Path, default = ROOT / 'results/dev')
    parser.add_argument('--device', default = 'cuda')
    args = parser.parse_args()
    assert args.measure_every % STRIDE == 0

    torch.set_float32_matmul_precision('high')
    part, parts = (int(v) for v in args.part.split('/'))
    seeds = (course_seeds(args.scenes) if args.course else heldout_seeds(args.scenes))[part::parts]
    open_loop = args.config in oneshot.CONFIGS
    assert not open_loop or args.state == 'true', 'the open-loop baselines run on ground-truth poses only'
    config = oneshot.CONFIGS[args.config] if open_loop else CONFIGS[args.config]
    needs_model = args.state != 'true' or (config.planner == 'cem' if open_loop else config.iterations > 0)
    world_model = WorldModel(config.world_model, args.device) if needs_model else None

    name = f'{args.state}_{args.config}{args.suffix}'
    folder = args.out / name / 'episodes'
    folder.mkdir(parents = True, exist_ok = True)

    results, start = [], time.time()
    for seed in seeds:
        if open_loop:
            r = oneshot.episode(seed, config, world_model, folder, args.sample_seed)
        else:
            env = VariedBoxEnv(seed = seed, resolution = 64, time_limit = 180.)
            observer = TrueObserver() if args.state == 'true' else CameraObserver(world_model, args.state, args.measure_every, seed)
            try:
                r = replan.episode(seed, config, world_model, env, observer, args.sample_seed, probe = Probe(env, folder))
            except RuntimeError as error:               # the first frame did not give four boxes: the episode scores 0
                print(f'{name} seed {seed}: FAILED {error}', flush = True)
                results.append(dict(seed = seed, peak_boxes = 0, final_boxes = 0, agent_s = 0., boxes = [], failed = str(error)))
                continue
            if args.state != 'true':
                r.update(observer.finish(folder, seed))
                r['agent_s'] += r['tracker_s']
        results.append(r)
        print(f'{name} seed {seed}: boxes {" / ".join(b["outcome"] for b in r["boxes"])}   peak {r["peak_boxes"]} final {r["final_boxes"]}   agent {r["agent_s"]:.2f} s  {r["steps"]} steps', flush = True)

    report = dict(config = asdict(config), state = args.state, measure_every = args.measure_every, episodes = results)
    (args.out / name / ('episodes.json' if parts == 1 else f'episodes_{part}.json')).write_text(json.dumps(report, indent = 1))
    print(f'== {name}: {len(results)} scenes, boxes stacked (peak) mean {np.mean([r["peak_boxes"] for r in results]):.2f} {sorted(Counter(r["peak_boxes"] for r in results).items())}, '
          f'reaching all 4 {100 * np.mean([r["peak_boxes"] >= 4 for r in results]):.0f}%, standing at the end mean {np.mean([r["final_boxes"] for r in results]):.2f}, '
          f'agent_s mean {np.mean([r["agent_s"] for r in results]):.2f}, {(time.time() - start) / len(results):.1f} s per episode', flush = True)


if __name__ == '__main__':
    main()

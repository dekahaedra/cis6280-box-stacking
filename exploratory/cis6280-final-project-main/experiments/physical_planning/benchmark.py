"""Bounded pilots and resumable official evaluation; no alternative task metric.

All runs invoke assignment.training.planning.evaluate in a fresh subprocess.
The agent sees RGB/subgoals/action history only. Simulation stays in evaluator.
"""
import argparse
from dataclasses import asdict
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def methods(head):
    from assignment.training.planning.physical import ScoreConfig
    common = dict(candidates=16, generate=16, execute=1, n_steps=10, lag=0, tau=.25)
    score_defaults = asdict(ScoreConfig())
    hybrid = dict(common, planner='physical', ranking='hybrid', readout_path=str(head), score=score_defaults)
    out = {
        'policy1': dict(kind='df', config=dict(generate=16, execute=1, n_steps=10, lag=0)),
        'unranked16': dict(kind='goal', config=dict(common, planner='physical', ranking='first')),
        'latent16': dict(kind='goal', config=common),
        'hybrid16': dict(kind='goal', config=hybrid),
    }
    # Small explicit search space; no automatic claim that any setting is best.
    variants = {
        'weight025': dict(score={'physics_weight': .25}),
        'weight100': dict(score={'physics_weight': 1.}),
        'no_edge_geometry': dict(score={'use_edge_geometry': False}),
        'no_release': dict(score={'use_release': False}),
        'no_motion': dict(score={'motion_weight': 0.}),
        'terminal_only': dict(score={'tail_weight': 1., 'tail_blocks': 1}),
        'candidates8': dict(candidates=8),
        'horizon8': dict(generate=8),
        'zero_physics': dict(score={'physics_weight': 0.}),
    }
    for name, changes in variants.items():
        config = dict(hybrid, **changes)
        config['score'] = dict(score_defaults, **changes.get('score', {}))
        out[name] = dict(kind='goal', config=config)
    return out


def scene_seeds(count, start=100000, split='val'):
    from assignment.training.data.signals import scene_split
    seeds = []
    while len(seeds) < count:
        if scene_split(start) == split:
            seeds.append(start)
        start += 1
    return seeds


def run(args):
    from assignment.training.planning.journal import atomic_json, fingerprint
    available = methods(args.head)
    if not set(args.methods).issubset(available) or len(set(args.methods)) != len(args.methods):
        raise ValueError('Unknown method')
    if 'latent16' not in args.methods:
        raise ValueError('Include latent16 for a matched compute baseline')
    if args.scenes < 1 or args.workers < 1 or args.videos < 0 or len(set(args.sample_seeds)) != len(args.sample_seeds):
        raise ValueError('Invalid scenes/workers/seeds')
    if args.official and (args.scenes != 300 or args.sample_seeds != [0, 2, 3]):
        raise ValueError('Official validation requires --scenes 300 --sample-seeds 0 2 3')
    seeds = scene_seeds(args.scenes)
    with np.load(args.inputs/'goals.npz', allow_pickle=False) as f:
        if not set(seeds).issubset(f['seeds'].tolist()):
            raise ValueError('Goal archive does not cover the requested official scenes')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(scene_seeds=seeds, sample_seeds=args.sample_seeds, methods=args.methods,
                method_configs={name: available[name] for name in args.methods},
                workers=args.workers, videos=args.videos, gpus='0', official_validation=args.official,
                task=dict(target_count=4, horizon=1795, resolution=128),
                limitation='Held-out scenes need the future staff command/goals; never substitute the code test split')
    plan_path = out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Output has a different evaluation plan; choose another OUT/RUN_NAME')
    atomic_json(plan_path, plan)
    for name in args.methods:
        item = available[name]
        folder = out/name
        folder.mkdir(exist_ok=True)
        cmd = [sys.executable, '-u', '-m', 'assignment.training.planning.evaluate',
               str(args.inputs/'policy.pt'), '--world-model', str(args.inputs/'world-model.pt'),
               '--kind', item['kind'], '--goals', str(args.inputs/'goals.npz'),
               '--configs', json.dumps(item['config'], separators=(',', ':')),
               '--scenes', str(args.scenes), '--sample-seeds', *map(str, args.sample_seeds),
               '--workers', str(args.workers), '--gpus', '0', '--horizon', '1795',
               '--target-count', '4', '--resolution', '128', '--start-seed', '100000',
               '--split', 'val', '--out-dir', str(folder/'reports'), '--resume-dir', str(folder/'episodes')]
        cmd += ['--videos', str(args.videos)]
        # No shell interpolation; exact argv is the command behind each result.
        atomic_json(folder/'command.json', dict(argv=cmd, method=name, config=item['config']))
        print(f'\nRunning {name}: {args.scenes} scenes x {len(args.sample_seeds)} sampler seeds', flush=True)
        env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID='0')
        with (folder/'run.log').open('a') as log:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, start_new_session=True)
            try:
                for line in p.stdout:
                    print(line, end='', flush=True)
                    log.write(line); log.flush()
                code = p.wait()
            except BaseException:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=15)
                raise
        if code:
            raise RuntimeError(f'{name} evaluation exited with {code}; inspect {folder}/run.log')
    return analyze(out)


def paired_interval(a, b, seed=6280, draws=4000):
    """Bootstrap scenes, averaging policy sampler seeds within each scene first."""
    keys_a = {(r['sample_seed'], r['scene_seed']) for r in a}
    keys_b = {(r['sample_seed'], r['scene_seed']) for r in b}
    if keys_a != keys_b:
        raise ValueError('Cannot pair different scenes/sampler seeds')
    by_a = {(r['sample_seed'], r['scene_seed']): r['max_placed'] for r in a}
    by_b = {(r['sample_seed'], r['scene_seed']): r['max_placed'] for r in b}
    scenes = sorted({s for _, s in keys_a})
    d = np.array([np.mean([by_a[k]-by_b[k] for k in keys_a if k[1] == s]) for s in scenes])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(len(d), size=(draws, len(d)))].mean(1)
    return dict(delta_mean_boxes=float(d.mean()), ci95=np.quantile(means, [.025, .975]).tolist(),
                independent_scenes=len(d), note='Development-validation, paired scene bootstrap; small pilots are noisy')


def analyze(out):
    from assignment.training.planning.journal import atomic_json
    out = Path(out)
    plan = json.loads((out/'plan.json').read_text())
    expected = {(k, s) for k in plan['sample_seeds'] for s in plan['scene_seeds']}
    rows, contexts, table = {}, {}, {}
    for name in plan['methods']:
        reports = sorted((out/name/'reports').glob('*.json'))
        episodes, context = [], None
        for path in reports:
            r = json.loads(path.read_text())
            assert r['task'] == dict(target_count=4, horizon=1795, terminate_on_ground=False)
            current = r['provenance']
            # Readout hash legitimately differs by method; all shared files,
            # code, environment, workers and GPU topology must match.
            c = dict(current, files={k: v for k, v in current['files'].items() if k != 'readout'})
            if context is not None and context != c:
                raise ValueError('Reports mix different software/hardware/assets')
            context = c
            episodes.extend(dict(e, sample_seed=r['sample_seed']) for e in r['episodes'])
        keys = [(r['sample_seed'], r['scene_seed']) for r in episodes]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            raise ValueError(f'{name}: incomplete/duplicate/wrong scene results')
        rows[name], contexts[name] = episodes, context
        table[name] = dict(episodes=len(episodes), mean_boxes=float(np.mean([r['max_placed'] for r in episodes])),
            mean_agent_s=float(np.mean([r['agent_s'] for r in episodes])),
            mean_episode_wall_s=float(np.mean([r['seconds'] for r in episodes])),
            success=float(np.mean([r['success'] for r in episodes])),
            auxiliary_changes=sum(r.get('auxiliary_changes', 0) for r in episodes),
            planner_selections=sum(r.get('planner_selections', 0) for r in episodes))
    if 'latent16' not in rows:
        raise ValueError('Include latent16 to measure the same-GPU compute baseline')
    baseline = contexts['latent16']
    for name in rows:
        if contexts[name] != baseline:
            raise ValueError('Compute comparison requires identical GPU/software/workers/shared inputs')
        ratio = table[name]['mean_agent_s']/max(table['latent16']['mean_agent_s'], 1e-9)
        table[name].update(compute_ratio=ratio, within_3x_cap=ratio <= 3,
                           paired_vs_latent=paired_interval(rows[name], rows['latent16']))
    result = dict(scope='Official validation' if plan['official_validation'] else 'Development pilot only',
        methods=table, published_baselines=dict(policy=1.27, planner=1.41),
        validation_performance_points_note='Performance points use separate held-out scenes; these are validation results')
    if 'hybrid16' in rows and 'unranked16' in rows:
        result['with_vs_without_world_model_ranking'] = paired_interval(rows['hybrid16'], rows['unranked16'])
    eligible = [k for k in table if k != 'policy1' and table[k]['within_3x_cap']]
    result['best_observed_eligible'] = min(eligible, key=lambda k: (-table[k]['mean_boxes'], table[k]['mean_agent_s']))
    result['selection_caution'] = 'Observed validation winner is not evidence of optimality/generalization; keep baseline if changes fail'
    atomic_json(out/'comparison.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def doctor(args):
    """Live CUDA/EGL preflight. Short actions are NOT reported as benchmark scores."""
    import torch
    from assignment.training.planning import evaluate as ev
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.journal import atomic_json
    from experiments.physical_readout.readout import state_digest
    torch.set_num_threads(1)
    seed = scene_seeds(1)[0]
    measurements = {}
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    try:
        for name in ('latent16', 'hybrid16'):
            env.reset(('init', seed)); env.env.resolution = 128
            item = methods(args.head)[name]
            agent = ev.make_agent(item['kind'], str(args.inputs/'policy.pt'), str(args.inputs/'world-model.pt'), item['config'])
            frames, first = ev.scene_goal_frames(str(args.inputs/'goals.npz'), seed)
            agent.reset(frames, first, seed)
            before = (state_digest(agent.policy), state_digest(agent.encoder))
            if getattr(agent, 'readout', None) is not None:
                assert not any(p.requires_grad for p in agent.readout.parameters())
            seconds = []
            for i in range(4):
                frame = np.concatenate(list(env.env.render()), axis=1)
                start = time.perf_counter()
                action = agent.step(frame)
                seconds.append(time.perf_counter()-start)
                if action.shape != (5, 25) or action.dtype != np.float32 or not np.isfinite(action).all() or np.abs(action).max() > 1:
                    raise ValueError('Invalid agent action')
                for a in action:
                    env.step(a)
            assert before == (state_digest(agent.policy), state_digest(agent.encoder))
            measurements[name] = dict(mean_warm_step_s=float(np.mean(seconds[1:])), models_unchanged=True,
                                      steps=4, auxiliary_changes=getattr(agent, 'auxiliary_changes', None))
    finally:
        env.close()
    report = dict(scope='CUDA/EGL integration preflight, not benchmark scores', gpu=torch.cuda.get_device_name(0),
                  measurements=measurements, warning='Use full-episode pilot agent_s for rubric compute ratio')
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out/'preflight.json', report)
    print(json.dumps(report, indent=2))


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    for name in ('run', 'doctor'):
        q = subs.add_parser(name)
        q.add_argument('--inputs', type=Path, required=True)
        q.add_argument('--head', type=Path, required=True)
        q.add_argument('--out', type=Path, required=True)
        if name == 'run':
            q.add_argument('--methods', nargs='+', default=['policy1', 'unranked16', 'latent16', 'hybrid16'])
            q.add_argument('--scenes', type=int, default=3)
            q.add_argument('--sample-seeds', type=int, nargs='+', default=[0])
            q.add_argument('--workers', type=int, default=1)
            q.add_argument('--videos', type=int, default=0)
            q.add_argument('--official', action='store_true')
    q = subs.add_parser('analyze'); q.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'run':
        run(args)
    elif args.command == 'doctor':
        doctor(args)
    else:
        analyze(args.out)


if __name__ == '__main__':
    main()

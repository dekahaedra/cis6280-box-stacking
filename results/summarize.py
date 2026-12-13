"""The official results table, from the JSON reports the course's evaluate.py wrote (results/official/).

    uv run python results/summarize.py

benchmark_s0            sampler seed 0, the 300 validation scenes in one call
benchmark_s2_chunk*     sampler seed 2, the same scenes in consecutive chunks (--start-seed, --scenes 10)
benchmark_s3_chunk*     sampler seed 3, likewise
timing20                the first 20 scenes, one worker on an otherwise idle GPU: the agent time that counts
baseline_timing         the course's baseline planner on the same GPU, one worker (5 scenes)
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'official'
TASK = dict(target_count = 4, horizon = 1795, terminate_on_ground = False)


def reports(pattern, ours = True):
    """Folders -> the episodes of their reports by scene seed."""
    out = {}
    for f in sorted(glob.glob(str(ROOT / pattern / '*.json'))):
        r = json.loads(Path(f).read_text())
        assert r['task'] == TASK and not r['code'].endswith('dirty') and (not ours or r['config'] == {}), f
        for e in r['episodes']:
            out[e['scene_seed']] = e
    return out


def row(label, scenes, seed, episodes, time = ''):
    p = np.array([e['max_placed'] for e in episodes])
    return f'| {label} | {scenes} | {seed} | {p.mean():.2f} | {100 * (p >= 4).mean():.1f}% | {100 * (p >= 3).mean():.1f}% | {time} |'


def main():
    runs = {0: reports('benchmark_s0'), 2: reports('benchmark_s2_chunk*'), 3: reports('benchmark_s3_chunk*')}
    order = sorted(runs[0])
    timing, baseline = list(reports('timing20').values()), list(reports('baseline_timing', ours = False).values())
    ours_s, base_s = (float(np.mean([e['agent_s'] for e in episodes])) for episodes in (timing, baseline))

    print('| Policy | Scenes | Sampler seed | Mean boxes | Reaching all 4 | Reaching at least 3 | Agent time per episode |')
    print('|---|---|---|---|---|---|---|')
    print('| Course baseline, policy alone (published) | 300 | 0, 2, 3 | 1.27 | 1.1% | 8.6% | |')
    print(f'| Course baseline, policy + planner (published) | 300 | 0, 2, 3 | 1.41 | 2.4% | 11.8% | {base_s:.1f} s (idle GPU, one worker, {len(baseline)} scenes) |')
    covered = {}
    for seed, run in runs.items():
        covered[seed] = next((i for i, s in enumerate(order) if s not in run), len(order))
        print(row('Ours', f'{len(run)} of 300', seed, list(run.values()), f'{np.mean([e["agent_s"] for e in run.values()]):.0f} s (shared GPU, several workers)'))
    everything = [e for run in runs.values() for e in run.values()]
    print(row('Ours, all episodes', len(everything), '0, 2, 3', everything))
    common = min(covered.values())
    if common < len(order):
        print(row('Ours, the scenes all three seeds have run', f'first {common} x 3', '0, 2, 3', [runs[seed][s] for seed in runs for s in order[:common]]))
    print(row('Ours, the agent-time run', f'first {len(timing)}', 0, timing, f'{ours_s:.1f} s (idle GPU, one worker) = {ours_s / base_s:.2f}x the baseline; limit 3x = {3 * base_s:.1f} s'))

    p = np.array([e['max_placed'] for e in everything])
    boot = [np.random.default_rng(0).choice(p, (10000, len(p))).mean(axis = 1)][0]
    print(f'\nmean boxes over all {len(p)} episodes: {p.mean():.3f}  (95% bootstrap interval {np.percentile(boot, 2.5):.2f} - {np.percentile(boot, 97.5):.2f}); episodes with 0..4 boxes: {np.bincount(p, minlength = 5).tolist()}')
    print('mean of the three per-seed means:', round(float(np.mean([np.mean([e['max_placed'] for e in run.values()]) for run in runs.values()])), 3))
    print('episodes with a box falling to the ground:', sum(e['ground_falls'] > 0 for e in everything), 'of', len(everything))


if __name__ == '__main__':
    main()

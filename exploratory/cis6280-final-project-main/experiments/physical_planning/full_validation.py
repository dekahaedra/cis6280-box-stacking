"""Full 300-scene, three-seed validation of the fixed five-shard hybrid.

Only orchestration/reporting is added. Each sampler seed invokes the unchanged
official evaluator with all 300 scenes and GPU-flexible per-episode journals. Completed
seed batches are reused without entering the evaluator again. Actual contexts
are retained across batches; no measurement is relabeled as a prior environment.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np

from assignment.training.planning.journal import atomic_json, digest, fingerprint
from experiments.physical_planning.benchmark import methods, scene_seeds
from experiments.physical_planning import head_comparison as h
from experiments.physical_planning import gpu_resume as gpu

ROOT = Path(__file__).resolve().parents[2]
SCENES = 300
TOTAL = 900
SEEDS = [0, 2, 3]
TASK = dict(target_count=4, horizon=1795, resolution=128)


def expected_config(head):
    return methods(head)['hybrid16']['config']


def load_seed(out, seed, plan, baseline_context):
    paths = sorted((Path(out)/f'seed-{seed}'/'reports').glob('*.json'))
    if not paths:
        raise h.IncompleteReports(f'Sampler seed {seed} is not complete')
    if len(paths) != 1:
        raise ValueError('Expected exactly one full report per sampler seed')
    try:
        report = json.loads(paths[0].read_text())
    except json.JSONDecodeError as error:
        raise h.IncompleteReports('Interrupted report write; resume from its original journal') from error
    scenes = plan['scene_seeds']
    if (report['kind'] != 'goal' or report['split'] != 'val' or report['sample_seed'] != seed
            or report['task'] != h.TASK or report['seeds'] != [scenes[0],scenes[-1]]
            or h.config_signature(report['config']) != h.config_signature(plan['config'])):
        raise ValueError('Completed report has a different task/seed/configuration')
    rows = report['episodes']
    if len(rows) != SCENES or [e['scene_seed'] for e in rows] != scenes:
        raise ValueError('Completed report must contain all 300 scenes exactly once in official order')
    context = report['provenance']
    if context['files'].get('readout') != h.NEW_HEAD_SHA or context['workers'] != plan['workers']:
        raise ValueError('Head or worker count differs from fixed run')
    h.check_core(context,baseline_context)
    headers = []
    for path in (Path(out)/f'seed-{seed}'/'episodes').glob('*/contract.json'):
        header = json.loads(path.read_text())
        if header['fingerprint'] == report['resume_contract']:
            headers.append((path,header))
    if len(headers) != 1:
        raise ValueError('Completed report must have its original journal contract')
    header_path,header = headers[0];contract = header['contract']
    gpu.require_compatible(contract,dict(contract,provenance=context))
    if (fingerprint(contract) != header['fingerprint']
            or contract['scene_seeds'] != scenes or contract['sample_seed'] != seed
            or contract['resolution'] != TASK['resolution'] or contract['videos'] != plan['videos']
            or contract['task'] != h.TASK or contract['config'] != report['config'] or contract['kind'] != 'goal'):
        raise ValueError('Original journal contract differs from completed report/plan')
    for e in rows:
        if (not isinstance(e['max_placed'],int) or not 0 <= e['max_placed'] <= 4
                or not np.isfinite(e['agent_s']) or e['agent_s'] < 0
                or not 0 < e['steps'] <= h.TASK['horizon']):
            raise ValueError('Invalid episode measurement')
    if (report['summary']['episodes'] != SCENES
            or not np.isclose(report['summary']['mean_max_placed'],np.mean([e['max_placed'] for e in rows]))):
        raise ValueError('Report summary does not match episode outcomes')
    execution = gpu.execution_contexts(header_path.parent, rows)
    for key,value in execution.items():
        if key in report and report[key] != value:
            raise ValueError('Report execution contexts differ from journal records')
    return [dict(e,sample_seed=seed) for e in rows],dict(context,**execution)


def validate_plan(plan):
    if (plan['scene_seeds'] != scene_seeds(SCENES) or plan['sample_seeds'] != SEEDS
            or plan['task'] != TASK or plan['total_episodes'] != TOTAL
            or plan['head_sha256'] != h.NEW_HEAD_SHA or plan['reference_archive_sha256'] != h.REFERENCE_SHA
            or h.config_signature(plan['config']) != h.config_signature(expected_config(Path('unused')))):
        raise ValueError('Full validation plan differs from the fixed experiment')


def hypothetical_points(mean_boxes, baseline=1.41):
    # A validation-only illustration of the Training-track F=1 formula. The
    # actual held-out baseline is unknown and no actual grade is inferred.
    raw = 10+10*(mean_boxes-baseline)
    return dict(baseline=baseline,track='Training',F=1.,unclipped=raw,
        rounded_clipped=int(round(float(np.clip(raw,0,20)))),
        label='Hypothetical validation-based points, conditional on eligibility; NOT actual Performance points')


def analyze(out, reference):
    out = Path(out)
    _,old_rows,old_contexts = h.references(reference)
    plan = json.loads((out/'plan.json').read_text());validate_plan(plan)
    baseline = old_contexts['latent16']
    batches,contexts,rows = {},{},[]
    for seed in SEEDS:
        try:
            batch,context = load_seed(out,seed,plan,baseline)
        except h.IncompleteReports:
            continue
        rows.extend(batch);contexts[str(seed)] = context
        batches[str(seed)] = h.statistics(batch)
    complete = len(rows) == TOTAL
    result = dict(status='complete' if complete else 'partial',official_validation_complete=complete,
        scope='Full 300-scene validation for Official results; not the staff-held-out Performance run',
        completed_episodes=len(rows),required_episodes=TOTAL,completed_sample_seeds=[int(s) for s in batches],
        remaining_sample_seeds=[s for s in SEEDS if str(s) not in batches],scenes=SCENES,sample_seeds=SEEDS,
        task=TASK,head_sha256=h.NEW_HEAD_SHA,per_seed=batches,
        published_baselines=dict(policy_mean_boxes=1.27,planner_mean_boxes=1.41),
        measured_summary=h.statistics(rows) if rows else None,
        peak_box_histogram={str(k):sum(e['max_placed']==k for e in rows) for k in range(5)},
        compute_ratio=None,reference_compute_under_3x=None,hypothetical_validation_points=None,
        actual_performance_points=None,old_head_executed=False,
        grading_note='Actual Performance points require the later 100 staff-held-out scenes, goals/command and held-out baseline.',
        provenance_by_sample_seed=contexts,reference_provenance=baseline,
        runtime_differences_by_seed={s:h.differences(h.shared_context({k:v for k,v in c.items() if k not in ('execution_contexts','episode_execution_contexts')}),h.shared_context(baseline)) for s,c in contexts.items()},
        execution_runtime_differences_by_seed={s:{key:h.differences(h.shared_context(c),h.shared_context(baseline)) for key,c in context['execution_contexts'].items()} for s,context in contexts.items()},
        partial_note='Counts include completed 300-episode reports. An interrupted batch may have additional saved journal episodes, which resume in Section 6. No partial subset is labeled as the full official result.')
    if rows:
        reference_seconds = float(np.mean([e['agent_s'] for e in old_rows['latent16']]))
        actual_contexts = [c for context in contexts.values() for c in context['execution_contexts'].values()]
        same_gpu = all(c['gpu_names']==baseline['gpu_names'] and c['gpus']==baseline['gpus'] for c in actual_contexts)
        same_workers = all(c['workers']==baseline['workers'] for c in actual_contexts)
        ratio = result['measured_summary']['mean_agent_s']/reference_seconds
        result.update(compute_ratio=ratio,reference_compute_under_3x=(ratio <= 3 and same_workers),
            historical_baseline_agent_s=reference_seconds,historical_baseline_episodes=len(old_rows['latent16']),
            historical_baseline_independent_scenes=12,same_gpu_as_reference=same_gpu,same_workers_as_reference=same_workers,
            compute_assumption='Per user instruction, compute the ratio and 3x check under an A100 assumption regardless of actual episode GPU; software differences are treated as negligible. Divide actual recorded mean agent_s by the saved 36-episode A100 visual baseline. This is an assumed A100-reference ratio, not a calibrated conversion of other-GPU times to A100 times. The denominator is a historical 12-scene subset, not a new matched 300-scene baseline.',
            compute_scope='A100-assumption historical-reference ratio; actual per-episode devices and raw times remain preserved.',
            compute_gpu_assumption='A100',gpu_time_normalization_applied=False)
    if complete:
        means = np.array([np.mean([e['max_placed'] for e in rows if e['scene_seed']==s]) for s in plan['scene_seeds']])
        rng = np.random.default_rng(6280)
        bootstrap = means[rng.integers(SCENES,size=(4000,SCENES))].mean(1)
        result.update(mean_boxes_ci95_scene_bootstrap=np.quantile(bootstrap,[.025,.975]).tolist(),
            independent_scenes=SCENES,hypothetical_validation_points=hypothetical_points(result['measured_summary']['mean_boxes']))
        result['partial_note'] = 'All 900 required scene/sampler-seed pairs are present.'
    atomic_json(out/'summary.json',result)
    display = {k:v for k,v in result.items() if k not in ('provenance_by_sample_seed','reference_provenance')}
    print(json.dumps(display,indent=2),flush=True)
    return result


def run_process(cmd, folder):
    with (folder/'run.log').open('a') as log:
        p = subprocess.Popen(cmd,cwd=ROOT,
            env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0'),
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        try:
            for line in p.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code = p.wait()
        except BaseException:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=15)
            raise
    if code:
        raise RuntimeError('Seed batch stopped; completed episode journals remain saved. Inspect the original error before resuming.')


def run(args):
    _,_,old_contexts = h.references(args.reference)
    if digest(args.head) != h.NEW_HEAD_SHA:
        raise ValueError('Full validation requires the verified five-shard head')
    if args.workers < 1 or args.videos < 0 or not 1 <= args.max_new_seeds <= 3:
        raise ValueError('Invalid workers/videos/seed-batch limit')
    scenes = scene_seeds(SCENES)
    with np.load(args.inputs/'goals.npz',allow_pickle=False) as f:
        if f['seeds'].tolist() != scenes:
            raise ValueError('Use the unchanged pinned goals file for all 300 validation scenes')
    config = expected_config(args.head)
    plan = dict(scene_seeds=scenes,sample_seeds=SEEDS,total_episodes=TOTAL,task=TASK,config=config,
        head_sha256=h.NEW_HEAD_SHA,workers=args.workers,videos=args.videos,reference_archive_sha256=h.REFERENCE_SHA,
        reference_policy='Historical A100 compute estimate with actual runtime versions retained',
        pretrained_inputs_and_scoring_unchanged=True)
    args.out.mkdir(parents=True,exist_ok=True)
    saved = args.out/'plan.json'
    if saved.exists() and json.loads(saved.read_text()) != plan:
        raise ValueError('Output plan differs; use the original settings or a new RUN_NAME')
    atomic_json(saved,plan)
    launched = 0
    for seed in SEEDS:
        try:
            load_seed(args.out,seed,plan,old_contexts['latent16'])
        except h.IncompleteReports:
            pass
        else:
            print(f'Sampler seed {seed}: complete; reusing all 300 saved episode results.',flush=True)
            continue
        if launched >= args.max_new_seeds:
            break
        folder = args.out/f'seed-{seed}';folder.mkdir(exist_ok=True)
        cmd = [sys.executable,'-u','-m','experiments.physical_planning.gpu_resume',str(args.inputs/'policy.pt'),
            '--world-model',str(args.inputs/'world-model.pt'),'--kind','goal','--goals',str(args.inputs/'goals.npz'),
            '--configs',json.dumps(config,separators=(',',':')),'--scenes','300','--sample-seeds',str(seed),
            '--workers',str(args.workers),'--gpus','0','--horizon','1795','--target-count','4','--resolution','128',
            '--start-seed','100000','--split','val','--out-dir',str(folder/'reports'),
            '--resume-dir',str(folder/'episodes'),'--videos',str(args.videos)]
        atomic_json(folder/'command.json',dict(argv=cmd,sample_seed=seed,config=config))
        print(f'Running full 300-scene batch for sampler seed {seed}; only the five-shard hybrid executes.',flush=True)
        run_process(cmd,folder)
        load_seed(args.out,seed,plan,old_contexts['latent16'])
        launched += 1
    result = analyze(args.out,args.reference)
    if not result['official_validation_complete']:
        print(f"PROGRESS: {result['completed_episodes']}/900 complete. Run Section 6 again for the next unfinished seed batch.",flush=True)
    else:
        print('COMPLETE: all 900 validation episodes are saved. Run Sections 7 and 8.',flush=True)
    return result


def main():
    def interrupted(signum,frame):
        raise KeyboardInterrupt('Interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    for command in ('run','analyze'):
        p = sub.add_parser(command);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
        if command == 'run':
            p.add_argument('--inputs',type=Path,required=True);p.add_argument('--head',type=Path,required=True)
            p.add_argument('--workers',type=int,default=3);p.add_argument('--videos',type=int,default=2)
            p.add_argument('--max-new-seeds',type=int,default=1)
    args = parser.parse_args()
    run(args) if args.command=='run' else analyze(args.out,args.reference)


if __name__=='__main__':
    main()

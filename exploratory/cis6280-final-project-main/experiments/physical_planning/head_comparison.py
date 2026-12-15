"""36 new-hybrid episodes versus immutable historical 12-scene references.

Original controller, evaluator, journal, score and strict benchmark comparison
are unchanged. This separate analysis labels cross-runtime scores as historical
development comparisons, and never invents a matched inference-cost ratio.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np

from experiments.physical_planning.benchmark import methods, scene_seeds, paired_interval
from assignment.training.planning.journal import atomic_json, digest

ROOT = Path(__file__).resolve().parents[2]
NEW_HEAD_SHA = 'd59e1d9ddd26cc5f316f7c4ff836e5ac4352a201fb571ade748651cf7c8356ea'
OLD_HEAD_SHA = 'feaf2e1d8d1134ae1250d98d347fd548b5e605e710959c7b974c65af7f045bad'
REFERENCE_SHA = 'd9def51a68ddb4e14018efbf85536f8a21c2776055ed2db1d4b51a7ad004e392'
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)
SEEDS = [0, 2, 3]


class IncompleteReports(ValueError):
    pass


def config_signature(config):
    return {k:v for k,v in config.items() if k != 'readout_path'}


def shared_context(context):
    return dict(context, files={k:v for k,v in context['files'].items() if k != 'readout'})


def differences(a, b, prefix=''):
    result = {}
    for key in sorted(set(a) | set(b)):
        name = prefix+key
        x,y = a.get(key),b.get(key)
        if isinstance(x,dict) and isinstance(y,dict):
            result.update(differences(x,y,name+'.'))
        elif x != y:
            result[name] = dict(new=x, reference=y)
    return result


def load_method(folder, config, scenes, head_sha=None):
    reports = sorted((Path(folder)/'reports').glob('*.json'))
    if len(reports) < 3:
        raise IncompleteReports('Expected three completed sampler-seed reports')
    if len(reports) != 3:
        raise ValueError('Extra or duplicate evaluator reports')
    rows, context, sample_seeds = [], None, []
    for path in reports:
        try:
            report = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise IncompleteReports('Interrupted report write; original journal can reconstruct it') from error
        if (report['task'] != TASK or report['kind'] != 'goal' or report['split'] != 'val'
                or config_signature(report['config']) != config_signature(config)):
            raise ValueError('Evaluator task/configuration differs from fixed comparison')
        if report['seeds'] != [scenes[0],scenes[-1]]:
            raise ValueError('Wrong scene range')
        sample_seeds.append(report['sample_seed'])
        current = report['provenance']
        if context is not None and current != context:
            raise ValueError('One cohort mixes software/hardware/weights/source')
        context = current
        if head_sha is not None and current['files'].get('readout') != head_sha:
            raise ValueError('Wrong structured-head checkpoint in evaluator report')
        episodes = report['episodes']
        if (len(episodes) != len(scenes) or {e['scene_seed'] for e in episodes} != set(scenes)
                or len({e['scene_seed'] for e in episodes}) != len(episodes)):
            raise ValueError('Wrong/incomplete/duplicate scenes in completed report')
        for e in episodes:
            if (not isinstance(e['max_placed'],int) or not 0 <= e['max_placed'] <= 4
                    or not np.isfinite(e['agent_s']) or e['agent_s'] < 0
                    or not 0 < e['steps'] <= TASK['horizon']):
                raise ValueError('Invalid episode outcome or timing')
            rows.append(dict(e,sample_seed=report['sample_seed']))
        if not np.isclose(report['summary']['mean_max_placed'],np.mean([e['max_placed'] for e in episodes])):
            raise ValueError('Saved summary differs from episode rows')
    if sorted(sample_seeds) != SEEDS:
        raise ValueError('Wrong or repeated sampler seeds')
    return rows, context


def references(path):
    path = Path(path)
    origin = json.loads((path/'reference-provenance.json').read_text())
    if origin['archive_sha256'] != REFERENCE_SHA:
        raise ValueError('Wrong historical evaluation archive')
    for name,expected in origin['files'].items():
        file = (path/name).resolve()
        if not file.is_relative_to(path.resolve()) or digest(file) != expected:
            raise ValueError('Historical reference content changed: '+name)
    plan = json.loads((path/'plan.json').read_text())
    if (plan['scene_seeds'] != scene_seeds(12) or plan['sample_seeds'] != SEEDS
            or plan['task'] != dict(target_count=4,horizon=1795,resolution=128)
            or plan['methods'] != ['unranked16','latent16','hybrid16']):
        raise ValueError('Reference does not contain the fixed twelve-scene comparison')
    factory = methods(Path('unused-reference-path'))
    rows,contexts = {},{}
    for method in plan['methods']:
        if config_signature(plan['method_configs'][method]['config']) != config_signature(factory[method]['config']):
            raise ValueError('Current scoring/proposal settings differ from historical reference')
        rows[method],contexts[method] = load_method(path/method,plan['method_configs'][method]['config'],
            plan['scene_seeds'],OLD_HEAD_SHA if method=='hybrid16' else None)
    baseline = shared_context(contexts['latent16'])
    if any(shared_context(c) != baseline for c in contexts.values()):
        raise ValueError('Historical references mix comparison environments')
    return plan,rows,contexts


def check_core(new, old):
    # Only the learned head changes. Software/GPU differences are disclosed
    # below; core algorithm, assets and shared model/goal contents must agree.
    if shared_context(new)['files'] != shared_context(old)['files'] or new['code'] != old['code']:
        raise ValueError('Core source/assets or shared policy/world-model/goals changed')


def statistics(rows):
    return dict(episodes=len(rows),mean_boxes=float(np.mean([e['max_placed'] for e in rows])),
        mean_agent_s=float(np.mean([e['agent_s'] for e in rows])),
        mean_final_count=float(np.mean([e['final_count'] for e in rows])),
        success=float(np.mean([e['success'] for e in rows])),
        planner_selections=sum(e.get('planner_selections',0) for e in rows),
        auxiliary_changes=sum(e.get('auxiliary_changes',0) for e in rows))


def analyze(out, reference):
    out,reference = Path(out),Path(reference)
    old_plan,old_rows,old_contexts = references(reference)
    plan = json.loads((out/'plan.json').read_text())
    if (plan['head_sha256'] != NEW_HEAD_SHA or plan['scene_seeds'] != old_plan['scene_seeds']
            or plan['sample_seeds'] != SEEDS or plan['new_episodes'] != 36
            or plan['reference_archive_sha256'] != REFERENCE_SHA
            or plan['task'] != dict(target_count=4,horizon=1795,resolution=128)
            or config_signature(plan['config']) != config_signature(methods(Path('unused'))['hybrid16']['config'])):
        raise ValueError('New run plan differs from fixed five-shard-head experiment')
    new,context = load_method(out/'hybrid16',plan['config'],plan['scene_seeds'],NEW_HEAD_SHA)
    check_core(context,old_contexts['latent16'])
    if context['workers'] != plan['workers']:
        raise ValueError('New reports differ from run worker count')
    table = {'five_shard_hybrid':dict(statistics(new),origin='new 36-episode evaluation')}
    cohorts = [('one_shard_hybrid','hybrid16'),('visual_reference','latent16'),('unranked_reference','unranked16')]
    paired = {}
    for label,method in cohorts:
        table[label] = dict(statistics(old_rows[method]),origin='saved historical evaluation; not rerun')
        paired[label] = paired_interval(new,old_rows[method])
        paired[label]['scope'] = 'Historical development score comparison; runtime differences may confound outcomes'
    diff = differences(shared_context(context),shared_context(old_contexts['latent16']))
    compatible = not diff
    ratio = table['five_shard_hybrid']['mean_agent_s']/table['visual_reference']['mean_agent_s'] if compatible else None
    by_scene = {str(seed):dict(five_shard_hybrid=float(np.mean([e['max_placed'] for e in new if e['scene_seed']==seed])),
        **{label:float(np.mean([e['max_placed'] for e in old_rows[method] if e['scene_seed']==seed])) for label,method in cohorts})
        for seed in plan['scene_seeds']}
    result = dict(scope='Fixed 12-scene development comparison, not official 300-scene or held-out results',
        primary_metric='Mean peak counted boxes',new_episodes=36,independent_scenes=12,sample_seeds=SEEDS,
        methods=table,paired_new_vs_reference=paired,per_scene=by_scene,
        context_differences=diff,strict_compute_compatible=compatible,compute_ratio=ratio,
        within_3x_cap=(ratio <= 3) if ratio is not None else None,
        compute_note=('Recorded provenance matches the historical visual baseline.' if compatible else
            'No formal compute ratio/eligibility claimed: a fresh matched visual baseline is needed.'),
        new_head_sha256=NEW_HEAD_SHA,reference_head_sha256=OLD_HEAD_SHA,
        old_structured_head_executed=False,reference_archive_sha256=plan['reference_archive_sha256'],
        provenance=dict(new=context,historical_visual=old_contexts['latent16']),
        interpretation='Paired intervals average sampler seeds within scene, then bootstrap 12 scenes; no guaranteed improvement.')
    atomic_json(out/'comparison.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_scene','provenance')},indent=2),flush=True)
    return result


def run(args):
    reference = Path(args.reference)
    old_plan,_,_ = references(reference)
    provenance = json.loads((reference/'reference-provenance.json').read_text())
    if digest(args.head) != NEW_HEAD_SHA:
        raise ValueError('This notebook requires the verified five-shard head')
    if args.workers < 1 or args.videos < 0:
        raise ValueError('Invalid workers/videos')
    with np.load(args.inputs/'goals.npz',allow_pickle=False) as f:
        if not set(old_plan['scene_seeds']).issubset(f['seeds'].tolist()):
            raise ValueError('Goals do not cover the fixed scenes')
    config = methods(args.head)['hybrid16']['config']
    plan = dict(scene_seeds=old_plan['scene_seeds'],sample_seeds=SEEDS,config=config,
        head_sha256=NEW_HEAD_SHA,new_episodes=36,workers=args.workers,videos=args.videos,
        reference_archive_sha256=provenance['archive_sha256'],task=dict(target_count=4,horizon=1795,resolution=128))
    args.out.mkdir(parents=True,exist_ok=True)
    saved = args.out/'plan.json'
    if saved.exists() and json.loads(saved.read_text()) != plan:
        raise ValueError('Existing output has a different plan; use a new RUN_NAME')
    atomic_json(saved,plan)
    try:
        load_method(args.out/'hybrid16',config,old_plan['scene_seeds'],NEW_HEAD_SHA)
    except IncompleteReports:
        pass
    else:
        print('All 36 saved reports are complete. Analyzing without launching GPU evaluation.',flush=True)
        return analyze(args.out,reference)
    folder = args.out/'hybrid16';folder.mkdir(exist_ok=True)
    cmd = [sys.executable,'-u','-m','assignment.training.planning.evaluate',str(args.inputs/'policy.pt'),
        '--world-model',str(args.inputs/'world-model.pt'),'--kind','goal','--goals',str(args.inputs/'goals.npz'),
        '--configs',json.dumps(config,separators=(',',':')),'--scenes','12','--sample-seeds','0','2','3',
        '--workers',str(args.workers),'--gpus','0','--horizon','1795','--target-count','4','--resolution','128',
        '--start-seed','100000','--split','val','--out-dir',str(folder/'reports'),
        '--resume-dir',str(folder/'episodes'),'--videos',str(args.videos)]
    atomic_json(folder/'command.json',dict(argv=cmd,config=config))
    print('Running only five-shard hybrid: 12 scenes × 3 sampler seeds = 36 episodes.',flush=True)
    with (folder/'run.log').open('a') as log:
        p = subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0'),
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
        raise RuntimeError('Evaluation stopped; inspect the printed log. Original journal resume checks remain strict.')
    return analyze(args.out,reference)


def main():
    signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt('Interrupted')))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    for command in ('run','analyze'):
        p = sub.add_parser(command);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
        if command=='run':
            p.add_argument('--inputs',type=Path,required=True);p.add_argument('--head',type=Path,required=True)
            p.add_argument('--workers',type=int,default=3);p.add_argument('--videos',type=int,default=2)
    args = parser.parse_args()
    run(args) if args.command=='run' else analyze(args.out,args.reference)


if __name__=='__main__':
    main()

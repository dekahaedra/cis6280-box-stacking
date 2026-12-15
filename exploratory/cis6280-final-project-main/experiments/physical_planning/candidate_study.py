"""Fixed sampled 32-candidate hybrid/ablation studies with per-episode resume.

Uses the course run_episode, task, summarize and timing unchanged. Only episode
selection, a registered agent factory, and study reporting are added. Sampling
is fixed before evaluation; no score is used to select scenes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np

from assignment.training.planning import evaluate as ev
from assignment.training.planning import journal as j
from experiments.physical_planning import gpu_resume as gpu
from experiments.physical_planning import head_comparison as h
from experiments.physical_planning.benchmark import methods, scene_seeds
from experiments.physical_planning.full_validation import run_process
from experiments.physical_planning.inputs import FILES

ROOT = Path(__file__).resolve().parents[2]
TASK = dict(target_count=4,horizon=1795,terminate_on_ground=False)
SEEDS = [0,2,3]
METHODS = dict(hybrid=['hybrid32'],ablations=['physical32','trajectory32'])
VARIANT = dict(hybrid32='hybrid',physical32='physical_only',trajectory32='trajectory_only')
REFERENCE_SHA = '4a96f802974a9b90f3fdd17c83d637b5c030843201df768b54b1dfffee98928c'
POLICY_SHA = '8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3'
BASELINE_SECONDS = 64.76388888888889
_AGENTS = {}
_original_make_agent = ev.make_agent


def selection_design():
    scenes = scene_seeds(300)
    full_rng,small_rng = random.Random(628032),random.Random(628033)
    full,small = [],[]
    for seed,nsmall in zip(SEEDS,[34,33,33]):
        chosen = sorted(full_rng.sample(scenes,100))
        full.extend(dict(scene_seed=s,sample_seed=seed) for s in chosen)
        small.extend(dict(scene_seed=s,sample_seed=seed) for s in sorted(small_rng.sample(chosen,nsmall)))
    return dict(schema='cis6280-candidates32-subsets-v1',population_scenes=scenes,
        population_sample_seeds=SEEDS,population_episodes=900,
        hybrid_selection_seed=628032,ablation_selection_seed=628033,
        sampling='Stratified without replacement: hybrid 100 pairs per sampler seed; nested ablations 34/33/33.',
        hybrid_pairs=full,ablation_pairs=small)


def load_design(path):
    design = json.loads(Path(path).read_text())
    if design != selection_design():
        raise ValueError('Episode selection differs from the fixed reproducible study')
    return design


def pairs_for(design, study):
    return design['hybrid_pairs' if study=='hybrid' else 'ablation_pairs']


def config_for(method, head):
    config = methods(head)['hybrid16']['config']
    return dict(config,candidates=32,planner='candidate32',score_variant=VARIANT[method])


def extension_hashes():
    folder = ROOT/'experiments/physical_planning'
    return {str(p.relative_to(ROOT)):j.digest(p) for p in
            [folder/'candidate_study.py',folder/'candidates32.py',folder/'gpu_resume.py']}


def make_agent(kind, checkpoint, world_model, config):
    if config.get('planner') != 'candidate32':
        return _original_make_agent(kind,checkpoint,world_model,config)
    if kind != 'goal':
        raise ValueError('The sampled study uses the goal planner')
    key=(checkpoint,world_model,json.dumps(config,sort_keys=True))
    if key not in _AGENTS:
        _AGENTS.clear()
        from experiments.physical_planning.candidates32 import Candidate32Agent
        kwargs=dict(config);kwargs.pop('planner')
        _AGENTS[key]=Candidate32Agent(checkpoint,'cuda',world_model=world_model,**kwargs)
    return _AGENTS[key]


def init_worker(counter,gpus):
    ev.init_worker(counter,gpus)
    ev.make_agent=make_agent


def expected_files():
    return dict(policy=POLICY_SHA,world_model=FILES['world-model.pt']['sha256'],
                goals=FILES['goals.npz']['sha256'],readout=h.NEW_HEAD_SHA)


def load_reference(path):
    reference=json.loads(Path(path).read_text())
    rows=reference['episodes']
    if (reference['archive_sha256']!=REFERENCE_SHA or reference['head_sha256']!=h.NEW_HEAD_SHA
            or len(rows)!=900 or reference['task']!=TASK
            or h.config_signature(reference['config'])!=h.config_signature(methods(Path('unused'))['hybrid16']['config'])
            or {(r['scene_seed'],r['sample_seed']) for r in rows}!={(s,k) for s in scene_seeds(300) for k in SEEDS}):
        raise ValueError('Wrong historical 16-candidate reference')
    return reference


def build_plan(study,head,design,reference,workers,videos):
    return dict(schema='cis6280-candidates32-study-v1',study=study,methods=METHODS[study],
        pairs=pairs_for(design,study),design_fingerprint=j.fingerprint(design),
        configurations={m:config_for(m,head) for m in METHODS[study]},task=TASK,resolution=128,
        videos=videos,workers=workers,required_episodes=len(pairs_for(design,study))*len(METHODS[study]),
        head_sha256=h.NEW_HEAD_SHA,reference_file_sha256=j.digest(reference),
        reference_archive_sha256=REFERENCE_SHA,extension_code=extension_hashes(),
        official_900_episode_result=False,compute_convention='A100 assumption; actual episode times/devices retained')


def validate_plan(plan,design,reference):
    study=plan['study']
    if study not in METHODS or plan['workers']<1 or plan['videos']<0:
        raise ValueError('Invalid study plan')
    head=Path(next(iter(plan['configurations'].values()))['readout_path'])
    if plan != build_plan(study,head,design,reference,plan['workers'],plan['videos']):
        raise ValueError('Saved study plan or code differs from the fixed experiment')


def batch_spec(plan,method,seed):
    scenes=[p['scene_seed'] for p in plan['pairs'] if p['sample_seed']==seed]
    config=plan['configurations'][method]
    identity=dict(kind='goal',config=config,sample_seed=seed,scene_seeds=scenes)
    return scenes,config,j.fingerprint(identity)[:16]


def check_context(context,plan,reference):
    if (context['files']!=expected_files() or context['workers']!=plan['workers']
            or context.get('extension_code')!=plan['extension_code']):
        raise ValueError('Episode weights/workers/extension code differ from fixed study')
    if context['code'] != reference['core_code']:
        raise ValueError('Core controller/evaluator/assets changed from the verified experiment')


def read_batch(out,plan,method,seed,reference):
    scenes,config,run_id=batch_spec(plan,method,seed)
    folder=Path(out)/method/f'seed-{seed}'
    path=folder/'episodes'/run_id
    header_path=path/'contract.json'
    if not header_path.exists():
        if any(folder.rglob('episode-*.json')) or (folder/'report.json').exists():
            raise ValueError('Saved rows/report exist without their expected contract')
        return [],{},False
    header=json.loads(header_path.read_text());contract=header['contract']
    expected=dict(kind='goal',config=config,scene_seeds=scenes,sample_seed=seed,task=TASK,
                  resolution=128,videos=plan['videos'],provenance=contract['provenance'])
    if contract != expected:
        raise ValueError('Journal scene/seed/config/task differs from the study plan')
    check_context(contract['provenance'],plan,reference)
    journal=j.Journal(path,contract)
    saved=journal.load()
    rows=[saved[s] for s in scenes if s in saved]
    details=gpu.execution_contexts(path,rows)
    for context in details['execution_contexts'].values():check_context(context,plan,reference)
    for row in rows:
        if (not isinstance(row['max_placed'],int) or not 0<=row['max_placed']<=4
                or not 0<row['steps']<=1795 or not np.isfinite(row['agent_s']) or row['agent_s']<0):
            raise ValueError('Invalid episode measurement')
    complete=len(rows)==len(scenes)
    report_path=folder/'report.json'
    if complete and not report_path.exists():
        # A runtime can die after its last atomic episode save but before report
        # writing. Reconstruct only metadata/aggregates; never replay episodes.
        j.atomic_json(report_path,dict(kind='goal',config=config,sample_seed=seed,
            scene_seeds=scenes,split='val',task=TASK,resolution=128,summary=episode_summary(rows),
            episodes=rows,provenance=contract['provenance'],resume_contract=journal.fingerprint,
            resume_policy=gpu.POLICY,recovered_from_journal=True,wall_s=None,
            provenance_scope='Recovered report: top-level provenance is the immutable original contract; execution_contexts identify actual episode devices.',**details))
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if (not complete or report['episodes']!=rows or report['config']!=config
                or report['sample_seed']!=seed or report['resume_contract']!=journal.fingerprint
                or report['task']!=TASK or report['summary']!=episode_summary(rows)
                or report.get('execution_contexts')!=details['execution_contexts']
                or report.get('episode_execution_contexts')!=details['episode_execution_contexts']):
            raise ValueError('Report differs from saved episodes/configuration')
        check_context(report['provenance'],plan,reference)
        gpu.require_compatible(contract,dict(contract,provenance=report['provenance']))
    # Every saved row counts toward progress, including interrupted batches.
    return [dict(row,sample_seed=seed) for row in rows],details,complete


def episode_summary(rows):
    result=ev.summarize(rows,4)
    return dict(result,mean_max_placed=float(np.mean([r['max_placed'] for r in rows])))


def evaluate_batch(args):
    design=load_design(args.design);reference=load_reference(args.reference)
    plan=json.loads((args.out/'plan.json').read_text());validate_plan(plan,design,args.reference)
    if args.method not in plan['methods'] or args.seed not in SEEDS:
        raise ValueError('Unknown study method/sampler seed')
    scenes,config,run_id=batch_spec(plan,args.method,args.seed)
    validate_inputs(args.inputs,args.head)
    provenance=j.provenance(args.inputs/'policy.pt',args.inputs/'world-model.pt',args.inputs/'goals.npz',
                            config,plan['workers'],[0])
    provenance['extension_code']=extension_hashes()
    check_context(provenance,plan,reference)
    contract=dict(kind='goal',config=config,scene_seeds=scenes,sample_seed=args.seed,task=TASK,
                  resolution=128,videos=plan['videos'],provenance=provenance)
    folder=args.out/args.method/f'seed-{args.seed}';folder.mkdir(parents=True,exist_ok=True)
    journal=gpu.GPUJournal(folder/'episodes'/run_id,contract)
    jobs=[('goal',str(args.inputs/'policy.pt'),str(args.inputs/'world-model.pt'),config,s,TASK,128,
           str(folder/'videos'/f'scene-{s}.mp4') if i<plan['videos'] else None,
           str(args.inputs/'goals.npz'),args.seed) for i,s in enumerate(scenes)]
    ctx=mp.get_context('spawn');start=time.monotonic()
    with journal.writer():
        with ProcessPoolExecutor(plan['workers'],mp_context=ctx,initializer=init_worker,
                                 initargs=(ctx.Value('i',0),[0])) as pool:
            rows=j.collect(pool,jobs,journal)
        details=gpu.execution_contexts(journal.path,rows)
        report=dict(kind='goal',config=config,sample_seed=args.seed,scene_seeds=scenes,split='val',task=TASK,
            resolution=128,summary=episode_summary(rows),episodes=rows,provenance=provenance,
            provenance_scope='Last invocation; actual episode devices are in execution_contexts.',
            resume_contract=journal.fingerprint,resume_policy=gpu.POLICY,wall_s=round(time.monotonic()-start,1),
            **details)
        j.atomic_json(folder/'report.json',report)


def validate_inputs(inputs,head):
    paths=dict(policy=inputs/'policy.pt',world_model=inputs/'world-model.pt',goals=inputs/'goals.npz',readout=head)
    if {k:j.digest(v) for k,v in paths.items()}!=expected_files():
        raise ValueError('Use the verified five-shard head and pinned evaluation inputs')
    with np.load(inputs/'goals.npz',allow_pickle=False) as f:
        if f['seeds'].tolist()!=scene_seeds(300):
            raise ValueError('Wrong goal population')


def interval(rows,other=None):
    """Scene-cluster bootstrap of the episode-weighted mean or paired difference.

    A sampled scene can have one, two or three sampler seeds. Resample entire
    scenes and divide resampled sums by resampled episode counts, preserving the
    estimand rather than silently assigning equal weight to unequal clusters.
    """
    if not rows:return None
    other_map=None if other is None else {(r['scene_seed'],r['sample_seed']):r for r in other}
    groups={}
    for row in rows:
        value=row['max_placed']
        if other_map is not None:value-=other_map[row['scene_seed'],row['sample_seed']]['max_placed']
        groups.setdefault(row['scene_seed'],[]).append(value)
    values=list(groups.values());sums=np.array([sum(v) for v in values]);counts=np.array([len(v) for v in values])
    indices=np.random.default_rng(628032).integers(len(values),size=(4000,len(values)))
    means=sums[indices].sum(1)/counts[indices].sum(1)
    return dict(mean=float(sums.sum()/counts.sum()),ci95=np.quantile(means,[.025,.975]).tolist(),
                independent_scenes=len(values),episodes=len(rows),method='Paired scene-cluster bootstrap' if other is not None else 'Scene-cluster bootstrap')


def collect_study(out,design,reference_path):
    out=Path(out);plan=json.loads((out/'plan.json').read_text());validate_plan(plan,design,reference_path)
    reference=load_reference(reference_path);all_rows={};contexts={};batches={}
    for method in plan['methods']:
        rows=[];contexts[method]={};batches[method]={}
        for seed in SEEDS:
            saved,details,complete=read_batch(out,plan,method,seed,reference)
            rows.extend(saved);contexts[method][str(seed)]=details
            batches[method][str(seed)]=dict(saved_episodes=len(saved),required_episodes=len(batch_spec(plan,method,seed)[0]),complete=complete)
        all_rows[method]=rows
    return plan,reference,all_rows,contexts,batches


def analyze(out,design_path,reference_path,control=None):
    out=Path(out);design=load_design(design_path)
    plan,reference,all_rows,contexts,batches=collect_study(out,design,reference_path)
    completed=sum(len(rows) for rows in all_rows.values());complete=completed==plan['required_episodes']
    statistics={}
    refmap={(r['scene_seed'],r['sample_seed']):r for r in reference['episodes']}
    control_rows=None;control_note='Not requested'
    if plan['study']=='ablations':
        control_note='Run the hybrid32 notebook first to enable the shared-100-episode comparison.'
        if control is not None and (Path(control)/'plan.json').exists():
            cp,_,cr,control_contexts,_=collect_study(control,design,reference_path)
            if cp['study']!='hybrid':raise ValueError('Control directory is not the hybrid32 study')
            control_rows={(r['scene_seed'],r['sample_seed']):r for r in cr['hybrid32']}
            control_note='Uses already saved hybrid32 rows on exactly the same episode pairs; no control rerun.'
            keys=[(p['scene_seed'],p['sample_seed']) for p in plan['pairs']]
            if all(key in control_rows for key in keys):
                j.atomic_json(out/'control-hybrid32-matched100.json',dict(source_plan=cp,
                    episodes=[control_rows[key] for key in keys],
                    provenance_by_seed=control_contexts['hybrid32'],
                    note='Already measured hybrid32 control rows; no new control episodes executed.'))
    for method,rows in all_rows.items():
        item=dict(saved_episodes=len(rows),required_episodes=len(plan['pairs']),complete=len(rows)==len(plan['pairs']),
                  measured=h.statistics(rows) if rows else None,mean_boxes_interval=interval(rows))
        if rows:
            item.update(a100_assumption_ratio=item['measured']['mean_agent_s']/BASELINE_SECONDS,
                        a100_assumption_under_3x=item['measured']['mean_agent_s']/BASELINE_SECONDS<=3)
        if item['complete']:
            matched=[refmap[r['scene_seed'],r['sample_seed']] for r in rows]
            item.update(historical_hybrid16_same_pairs=h.statistics(matched),paired_vs_historical_hybrid16=interval(rows,matched))
            if control_rows is not None:
                missing=[r for r in rows if (r['scene_seed'],r['sample_seed']) not in control_rows]
                if not missing:
                    matched=[control_rows[r['scene_seed'],r['sample_seed']] for r in rows]
                    item.update(hybrid32_same_pairs=h.statistics(matched),paired_vs_hybrid32=interval(rows,matched))
                else:item['missing_hybrid32_control_episodes']=len(missing)
        statistics[method]=item
    pair_comparison=None
    if plan['study']=='ablations' and complete:
        pair_comparison=interval(all_rows['physical32'],all_rows['trajectory32'])
    summary=dict(schema=plan['schema'],study=plan['study'],status='complete' if complete else 'partial',
        completed_episodes=completed,required_episodes=plan['required_episodes'],methods=statistics,batches=batches,
        sampling_design_fingerprint=plan['design_fingerprint'],sampling_design=design,
        candidates=32,task=TASK,head_sha256=h.NEW_HEAD_SHA,official_900_episode_result=False,
        scope='Fixed reproducible exploratory validation subset; not the full official or staff-held-out evaluation.',
        published_baselines=dict(policy=1.27,planner=1.41),actual_performance_points=None,
        physical_minus_trajectory=pair_comparison,control_note=control_note,
        historical_baseline_agent_s=BASELINE_SECONDS,
        compute_assumption='User A100 convention: raw actual mean agent_s / historical 36-episode A100 baseline 64.7639 s; no GPU-time calibration. Actual per-episode devices are retained.',
        provenance_by_method_seed=contexts,
        comparison_note='Historical 16-candidate comparisons reuse saved outcomes, not new matched-device runs. Subset intervals describe development evidence; no actual Performance grade is inferred.')
    j.atomic_json(out/'summary.json',summary)
    print(f"{summary['status'].upper()}: {completed}/{plan['required_episodes']} saved episodes (includes interrupted batches).",flush=True)
    for method,item in statistics.items():
        if item['measured']:
            print(f"{method}: {item['saved_episodes']}/{item['required_episodes']}  mean_peak_boxes={item['measured']['mean_boxes']:.4f}  A100-assumption ratio={item['a100_assumption_ratio']:.3f}",flush=True)
        if 'paired_vs_hybrid32' in item:print('  versus hybrid32 on same 100:',json.dumps(item['paired_vs_hybrid32']),flush=True)
        if 'paired_vs_historical_hybrid16' in item:print('  versus historical hybrid16 on same pairs:',json.dumps(item['paired_vs_historical_hybrid16']),flush=True)
    return summary


def run(args):
    design=load_design(args.design);reference=load_reference(args.reference)
    if args.workers<1 or args.videos<0 or args.max_new_batches<1:
        raise ValueError('Invalid workers/videos/batch limit')
    validate_inputs(args.inputs,args.head)
    plan=build_plan(args.study,args.head,design,args.reference,args.workers,args.videos)
    args.out.mkdir(parents=True,exist_ok=True);path=args.out/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError('Saved plan differs; retain the original settings and source')
    j.atomic_json(path,plan)
    launched=0
    for method in plan['methods']:
        for seed in SEEDS:
            rows,_,complete=read_batch(args.out,plan,method,seed,reference)
            n=len(batch_spec(plan,method,seed)[0])
            if complete:
                print(f'{method} seed {seed}: reusing {n}/{n} completed episodes.',flush=True)
                continue
            if launched>=args.max_new_batches:break
            folder=args.out/method/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u','-m','experiments.physical_planning.candidate_study','evaluate-batch',
                '--inputs',str(args.inputs),'--head',str(args.head),'--design',str(args.design),
                '--reference',str(args.reference),'--out',str(args.out),'--method',method,'--seed',str(seed)]
            j.atomic_json(folder/'command.json',dict(argv=cmd,method=method,sample_seed=seed,config=plan['configurations'][method]))
            print(f'Running {method}, sampler seed {seed}: {len(rows)} saved, {n-len(rows)} remaining.',flush=True)
            run_process(cmd,folder)
            if not read_batch(args.out,plan,method,seed,reference)[2]:
                raise RuntimeError('Evaluator returned without completing its batch')
            launched+=1
        if launched>=args.max_new_batches:break
    return analyze(args.out,args.design,args.reference,args.control)


def doctor(args):
    """Real CUDA/EGL preflight with 32 candidates and the selected score modes."""
    import torch
    from assignment.training.data.task import StackTaskEnv,TaskConfig
    from experiments.physical_readout.readout import state_digest
    validate_inputs(args.inputs,args.head);torch.set_num_threads(1)
    seed=scene_seeds(1)[0];measurements={}
    env=StackTaskEnv(TaskConfig(**TASK),seed)
    try:
        for method in METHODS[args.study]:
            env.reset(('init',seed));env.env.resolution=128
            agent=make_agent('goal',str(args.inputs/'policy.pt'),str(args.inputs/'world-model.pt'),config_for(method,args.head))
            frames,first=ev.scene_goal_frames(str(args.inputs/'goals.npz'),seed);agent.reset(frames,first,seed)
            before=[state_digest(m) for m in (agent.policy,agent.encoder,agent.readout)]
            seconds=[]
            for _ in range(4):
                frame=np.concatenate(list(env.env.render()),axis=1);start=time.perf_counter();action=agent.step(frame)
                seconds.append(time.perf_counter()-start)
                if action.shape!=(5,25) or action.dtype!=np.float32 or not np.isfinite(action).all() or np.abs(action).max()>1:
                    raise ValueError('Invalid action')
                assert agent.last_score['quality'].shape==(32,16)
                for a in action:env.step(a)
            assert before==[state_digest(m) for m in (agent.policy,agent.encoder,agent.readout)]
            assert not any(p.requires_grad for m in (agent.policy,agent.encoder,agent.readout) for p in m.parameters())
            measurements[method]=dict(candidates=32,quality_shape=[32,16],steps=4,models_frozen_and_unchanged=True,
                warm_agent_s=float(np.mean(seconds[1:])),auxiliary_changes=agent.auxiliary_changes)
    finally:env.close()
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(scope='32-candidate CUDA/EGL preflight, not scored full episodes',gpu=torch.cuda.get_device_name(0),measurements=measurements)
    j.atomic_json(args.out/'preflight.json',report);print(json.dumps(report,indent=2),flush=True)


def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='command',required=True)
    for command in ('run','analyze','evaluate-batch','doctor'):
        p=subs.add_parser(command);p.add_argument('--out',type=Path,required=True)
        if command!='doctor':
            p.add_argument('--design',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
        if command in ('run','doctor','evaluate-batch'):
            p.add_argument('--inputs',type=Path,required=True);p.add_argument('--head',type=Path,required=True)
        if command in ('run','doctor'):p.add_argument('--study',choices=list(METHODS),required=True)
        if command=='run':
            p.add_argument('--workers',type=int,default=3);p.add_argument('--videos',type=int,default=2)
            p.add_argument('--max-new-batches',type=int,default=1)
        if command in ('run','analyze'):p.add_argument('--control',type=Path)
        if command=='evaluate-batch':
            p.add_argument('--method',choices=list(VARIANT),required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    args=parser.parse_args()
    if args.command=='run':run(args)
    elif args.command=='analyze':analyze(args.out,args.design,args.reference,args.control)
    elif args.command=='doctor':doctor(args)
    else:evaluate_batch(args)


if __name__=='__main__':main()

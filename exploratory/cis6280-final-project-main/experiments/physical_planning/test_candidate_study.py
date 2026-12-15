"""CPU tests for sampled studies, score semantics, pairing and interrupted resume.

Synthetic episodes below are temporary tests, never reported experiment data.
"""
import contextlib
import copy
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch import nn

from assignment.training.planning import evaluate as ev
from assignment.training.planning import journal as j
from assignment.training.planning.physical import PhysicalScore,ScoreConfig,PhysicalPlanningAgent
from experiments.physical_planning import candidate_study as s
from experiments.physical_planning.candidates32 import AblationScore,Candidate32Agent
from experiments.physical_planning.test_physical import scene,TinyPolicy,TinyEncoder


def fixture_reference():
    packaged=s.ROOT/'reference-hybrid16-full300.json'
    if packaged.exists():return json.loads(packaged.read_text())
    with zipfile.ZipFile(s.ROOT/'physical-v1-five-shards-full300-w3-results.zip') as z:
        reports=[json.loads(z.read(name)) for name in sorted(z.namelist()) if '/reports/' in name and name.endswith('.json')]
    return dict(archive_sha256=s.REFERENCE_SHA,head_sha256=s.h.NEW_HEAD_SHA,task=s.TASK,
        config=reports[0]['config'],core_code=reports[0]['provenance']['code'],
        episodes=[dict(e,sample_seed=r['sample_seed']) for r in reports for e in r['episodes']])


class NumericScore(AblationScore):
    def forward(self,output):return dict(quality=output[...,0])


def worker_probe():
    return dict(factory_module=ev.make_agent.__module__,episode_module=ev.run_episode.__module__,
                visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def inputs(self):
        future=torch.zeros(2,8,59);future[0,-1,0]=4;future[1,:,0]=3
        current=torch.zeros(59);current[0]=2
        return torch.tensor([0.,100.]),torch.tensor(1.),future,current

    def test_terminal_and_trajectory_are_distinct_objectives(self):
        args=self.inputs()
        physical,info=NumericScore('physical_only').rank(*args)
        trajectory,_=NumericScore('trajectory_only').rank(*args)
        self.assertEqual(int(physical.argmin()),0);self.assertEqual(int(trajectory.argmin()),1)
        torch.testing.assert_close(physical,torch.tensor([-4.,-3.]))
        self.assertNotIn('physical_progress',info)

    def test_ablation_scores_ignore_visual_cost_and_trust_region(self):
        distance,gap,future,current=self.inputs()
        for mode in ('physical_only','trajectory_only'):
            score=NumericScore(mode)
            a,_=score.rank(distance,gap,future,current)
            b,_=score.rank(distance.flip(0)*1000,torch.tensor(1e-9),future,current)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertTrue(torch.isfinite(a).all())

    def test_physical_only_ignores_current_and_all_earlier_states(self):
        distance,gap,future,current=self.inputs();score=NumericScore('physical_only')
        a,_=score.rank(distance,gap,future,current)
        future[:,:-1]=1000;current[:]=torch.nan
        b,_=score.rank(distance,gap,future,current)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_trajectory_formula_matches_existing_hybrid_progress_exactly(self):
        future=torch.stack([scene('tower'),scene('separate')])[:,None].expand(-1,16,-1).clone()
        future[0,:3]=scene('separate');current=scene('tower')
        distance=torch.tensor([0.,.01]);gap=torch.tensor(1.)
        _,original=PhysicalScore().rank(distance,gap,future,current)
        cost,info=AblationScore('trajectory_only').rank(distance,gap,future,current)
        torch.testing.assert_close(cost,-original['physical_progress'],rtol=0,atol=0)
        torch.testing.assert_close(info['quality'],original['quality'],rtol=0,atol=0)

    def test_nonfinite_physical_predictions_raise_without_visual_fallback(self):
        args=list(self.inputs());args[2][:]=torch.nan
        for mode in ('physical_only','trajectory_only'):
            with self.assertRaises(FloatingPointError):NumericScore(mode).rank(*args)

    def test_hybrid_agent_matches_existing_planner_with_32_candidates(self):
        info=dict(encoder='fake',z_mean=[0.]*192,z_std=[1.]*192,action_mean=[0.]*125,action_std=[1.]*125)
        class Head(nn.Module):
            def predict_sequence(self,latents,history=None):return scene().expand(*latents.shape[:-1],59).clone()
        meta={'contract':{'provenance':{'checkpoint_sha256':s.expected_files()['world_model']}}}
        with patch('assignment.training.planning.agent.load_policy',side_effect=lambda *a:(TinyPolicy(),info)),\
             patch('assignment.training.training.jepa.load_model',side_effect=lambda *a:(TinyEncoder(),{})),\
             patch('assignment.training.planning.agent.Path.exists',return_value=True),\
             patch('assignment.training.planning.physical.load_readout',side_effect=lambda *a:(Head(),meta)),\
             patch('assignment.training.planning.physical.sha256',return_value=s.expected_files()['world_model']):
            kwargs=dict(device='cpu',world_model='fake',readout_path='fake',candidates=32,generate=4)
            original=PhysicalPlanningAgent('fake',**kwargs);new=Candidate32Agent('fake',score_variant='hybrid',**kwargs)
            physical=Candidate32Agent('fake',score_variant='physical_only',**kwargs)
            trajectory=Candidate32Agent('fake',score_variant='trajectory_only',**kwargs)
        first=np.zeros((8,8,3),np.uint8);goals=np.full((1,8,8,3),200,np.uint8)
        for agent in (original,new,physical,trajectory):agent.reset(goals,first,6280)
        for i in range(5):
            frame=first+i*10
            np.testing.assert_array_equal(original.step(frame),new.step(frame))
            torch.testing.assert_close(original.last_score['physical_progress'],new.last_score['physical_progress'],rtol=0,atol=0)
            for agent in (physical,trajectory):
                action=agent.step(frame);self.assertEqual(action.shape,(5,25))
                self.assertEqual(agent.last_score['quality'].shape,(32,4))


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='candidate-study-test-');self.root=Path(self.temp.name)
        self.design=self.root/'design.json';j.atomic_json(self.design,s.selection_design())
        self.reference=self.root/'reference.json';j.atomic_json(self.reference,fixture_reference())
        self.inputs=self.root/'inputs';self.inputs.mkdir();self.head=self.root/'head.pt';self.head.write_bytes(b'fixture')
        self.args=SimpleNamespace(study='hybrid',out=self.root/'hybrid',design=self.design,reference=self.reference,
            inputs=self.inputs,head=self.head,workers=3,videos=2,max_new_batches=1,control=None)
        self.calls=[]

    def tearDown(self):self.temp.cleanup()

    def provenance(self,plan,gpu='A100'):
        return dict(files=s.expected_files(),code=fixture_reference()['core_code'],
            extension_code=plan['extension_code'],software={'python':'fixture'},workers=plan['workers'],gpus=[0],gpu_names=[gpu])

    def row(self,scene,peak=2):
        return dict(scene_seed=scene,max_placed=peak,agent_s=100.,steps=1795,success=False,
            grasp_steps=1,lifted_steps=5,ground_falls=0,final_count=1,planner_selections=359,auxiliary_changes=30)

    def evaluator(self,cmd,folder,limit=None,gpu='A100'):
        self.calls.append(cmd);method=cmd[cmd.index('--method')+1];seed=int(cmd[cmd.index('--seed')+1])
        out=Path(cmd[cmd.index('--out')+1]);plan=json.loads((out/'plan.json').read_text())
        scenes,config,run_id=s.batch_spec(plan,method,seed)
        contract=dict(kind='goal',config=config,scene_seeds=scenes,sample_seed=seed,task=s.TASK,resolution=128,
            videos=2,provenance=self.provenance(plan,gpu))
        journal=s.gpu.GPUJournal(folder/'episodes'/run_id,contract)
        saved=journal.load();todo=[scene for scene in scenes if scene not in saved]
        for scene in todo if limit is None else todo[:limit]:journal.save(self.row(scene))
        return journal

    def execute(self,callback=None):
        with patch.object(s,'validate_inputs'),patch.object(s,'run_process',side_effect=callback or self.evaluator),contextlib.redirect_stdout(io.StringIO()):
            return s.run(self.args)

    def analyze(self,out=None,control=None):
        with contextlib.redirect_stdout(io.StringIO()):return s.analyze(out or self.args.out,self.design,self.reference,control)

    def test_selection_is_fixed_unique_nested_and_sampler_balanced(self):
        d=s.selection_design();self.assertEqual(d,s.selection_design())
        full={(p['scene_seed'],p['sample_seed']) for p in d['hybrid_pairs']}
        small={(p['scene_seed'],p['sample_seed']) for p in d['ablation_pairs']}
        self.assertEqual(len(full),300);self.assertEqual(len(small),100);self.assertTrue(small<full)
        self.assertEqual([sum(p['sample_seed']==k for p in d['hybrid_pairs']) for k in s.SEEDS],[100]*3)
        self.assertEqual([sum(p['sample_seed']==k for p in d['ablation_pairs']) for k in s.SEEDS],[34,33,33])

    def test_selection_changes_rejected(self):
        d=s.selection_design();d['hybrid_pairs'].reverse();j.atomic_json(self.design,d)
        with self.assertRaisesRegex(ValueError,'selection differs'):self.execute()

    def test_only_candidate_count_and_explicit_variant_dispatch_change(self):
        base=s.methods(self.head)['hybrid16']['config']
        for method in s.VARIANT:
            new=s.config_for(method,self.head)
            self.assertEqual(new['candidates'],32)
            new.pop('score_variant');new.pop('planner');new['candidates']=16
            baseline=dict(base);baseline.pop('planner')
            self.assertEqual(new,baseline)

    def test_hybrid_runs_300_then_reuses_all_completed_batches(self):
        for expected in (100,200,300):self.assertEqual(self.execute()['completed_episodes'],expected)
        result=self.execute();self.assertEqual(len(self.calls),3)
        self.assertEqual(result['status'],'complete');self.assertFalse(result['official_900_episode_result'])
        self.assertEqual(result['methods']['hybrid32']['paired_vs_historical_hybrid16']['episodes'],300)

    def test_missing_final_report_recovers_from_journals_without_replaying(self):
        self.execute();path=next(self.args.out.rglob('report.json'));path.unlink()
        result=self.analyze()
        self.assertEqual(result['completed_episodes'],100)
        self.assertTrue(json.loads(path.read_text())['recovered_from_journal'])
        self.assertEqual(len(self.calls),1)

    def test_ablation_runs_only_two_modes_and_exactly_200_episodes(self):
        self.args.study='ablations';self.args.out=self.root/'ablations';self.args.max_new_batches=3
        result=self.execute();self.assertEqual(result['completed_episodes'],100)
        self.assertEqual({cmd[cmd.index('--method')+1] for cmd in self.calls},{'physical32'})
        result=self.execute();self.assertEqual(result['completed_episodes'],200)
        self.assertEqual(result['physical_minus_trajectory']['mean'],0.)
        self.assertEqual(set(result['methods']),{'physical32','trajectory32'})
        self.assertEqual(len(self.calls),6);self.assertIsNone(result['actual_performance_points'])

    def test_partial_count_includes_rows_without_any_completed_report(self):
        def interrupted(cmd,folder):
            self.evaluator(cmd,folder,limit=7)
            raise RuntimeError('fixture interruption')
        with self.assertRaisesRegex(RuntimeError,'interruption'):self.execute(interrupted)
        result=self.analyze();self.assertEqual(result['completed_episodes'],7)
        self.assertEqual(result['status'],'partial')
        self.assertNotIn('paired_vs_historical_hybrid16',result['methods']['hybrid32'])

    def test_gpu_change_reuses_saved_rows_and_preserves_old_bytes(self):
        def interrupted(cmd,folder):
            self.evaluator(cmd,folder,limit=7);raise RuntimeError('stop')
        with self.assertRaises(RuntimeError):self.execute(interrupted)
        path=next(self.args.out.rglob('contract.json'));record=next(path.parent.glob('episode-*.json'))
        original=(path.read_bytes(),record.read_bytes())
        def resume(cmd,folder):return self.evaluator(cmd,folder,gpu='H100')
        result=self.execute(resume)
        self.assertEqual(result['completed_episodes'],100)
        self.assertEqual((path.read_bytes(),record.read_bytes()),original)
        contexts=result['provenance_by_method_seed']['hybrid32']['0']['execution_contexts']
        self.assertEqual({p['gpu_names'][0] for p in contexts.values()},{'A100','H100'})

    def test_ablation_uses_saved_hybrid_control_on_exact_same_100_pairs(self):
        self.args.max_new_batches=3;self.execute();control=self.args.out
        self.args.study='ablations';self.args.out=self.root/'ablations';self.args.control=control;self.args.max_new_batches=6
        result=self.execute()
        for item in result['methods'].values():
            self.assertEqual(item['hybrid32_same_pairs']['episodes'],100)
            self.assertEqual(item['paired_vs_hybrid32']['mean'],0.)
            self.assertEqual(item['paired_vs_hybrid32']['episodes'],100)

    def test_changed_workers_or_config_cannot_reuse_results(self):
        self.execute();self.args.workers=4
        with self.assertRaisesRegex(ValueError,'Saved plan'):self.execute()
        self.args.workers=3;p=self.args.out/'plan.json';plan=json.loads(p.read_text())
        plan['configurations']['hybrid32']['score']['physics_weight']=1;j.atomic_json(p,plan)
        with self.assertRaises(ValueError):self.analyze()

    def test_episode_tampering_rejected(self):
        self.execute();path=next(self.args.out.rglob('episode-*.json'));r=json.loads(path.read_text())
        r['episode']['max_placed']=4;j.atomic_json(path,r)
        with self.assertRaisesRegex(ValueError,'resume record'):self.analyze()

    def test_cluster_interval_preserves_episode_weighted_mean(self):
        rows=[dict(scene_seed=1,sample_seed=i,max_placed=0) for i in range(3)]
        rows.append(dict(scene_seed=2,sample_seed=0,max_placed=4))
        result=s.interval(rows);self.assertEqual(result['mean'],1.)
        self.assertEqual(result['independent_scenes'],2)
        paired=s.interval(rows,[dict(r,max_placed=r['max_placed']-1) for r in rows])
        self.assertEqual(paired['mean'],1.);self.assertEqual(paired['ci95'],[1.,1.])

    def test_actual_original_episode_collector_is_used_by_evaluate_batch(self):
        # Exercise evaluator orchestration, real hashing/journals/report writing,
        # and the course collect/summarize; substitute only CPU episode workers.
        self.args.max_new_batches=1
        def batch(cmd,folder):
            args=SimpleNamespace(inputs=self.inputs,head=self.head,design=self.design,reference=self.reference,
                out=self.args.out,method=cmd[cmd.index('--method')+1],seed=int(cmd[cmd.index('--seed')+1]))
            plan=json.loads((args.out/'plan.json').read_text())
            provenance=self.provenance(plan)
            provenance.pop('extension_code')
            with patch.object(j,'provenance',return_value=provenance),\
                 patch.object(s,'ProcessPoolExecutor',side_effect=lambda *a,**kw:ThreadPoolExecutor(a[0])),\
                 patch.object(ev,'run_episode',side_effect=lambda job:self.row(job[4])) as worker:
                s.evaluate_batch(args)
            self.assertEqual(worker.call_count,100)
            report=json.loads((folder/'report.json').read_text())
            self.assertEqual(report['summary']['episodes'],100)
            self.assertEqual(len(report['episode_execution_contexts']),100)
        result=self.execute(batch);self.assertEqual(result['completed_episodes'],100)

    def test_spawned_worker_registers_factory_and_keeps_original_episode_loop(self):
        ctx=mp.get_context('spawn')
        with ProcessPoolExecutor(1,mp_context=ctx,initializer=s.init_worker,
                                 initargs=(ctx.Value('i',0),[0])) as pool:
            result=pool.submit(worker_probe).result(timeout=30)
        self.assertEqual(result['factory_module'],'experiments.physical_planning.candidate_study')
        self.assertEqual(result['episode_module'],'assignment.training.planning.evaluate')
        self.assertEqual(result['visible_devices'],'0')


if __name__=='__main__':unittest.main(verbosity=2)

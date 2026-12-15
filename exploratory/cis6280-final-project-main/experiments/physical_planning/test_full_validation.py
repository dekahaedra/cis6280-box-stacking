"""CPU fixtures for 900-episode orchestration, resumability and grade labeling.

Synthetic reports are temporary software tests, not actual evaluation results.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.physical_planning import full_validation as f
from experiments.physical_planning.test_head_comparison import copy_reference


def fixture_report(out, seed, reference, config, python='3.13.18', workers=3):
    source = next((reference/'hybrid16/reports').glob('*.json'))
    report = json.loads(source.read_text())
    scenes = f.scene_seeds(300)
    template = copy.deepcopy(report['episodes'][0])
    rows = []
    for i,s in enumerate(scenes):
        e = copy.deepcopy(template);e.update(scene_seed=s,max_placed=i%5,agent_s=66.,final_count=0)
        rows.append(e)
    report.update(config=config,sample_seed=seed,seeds=[scenes[0],scenes[-1]],episodes=rows,
                  summary=dict(episodes=300,mean_max_placed=2.))
    context = report['provenance'];context['files']['readout']=f.h.NEW_HEAD_SHA
    context['software']['python']=python;context['workers']=workers
    contract = dict(kind='goal',config=config,scene_seeds=scenes,sample_seed=seed,
        task=f.h.TASK,resolution=128,videos=2,provenance=context)
    report['resume_contract']=f.fingerprint(contract)
    run_id=f.fingerprint(dict(kind='goal',config=config,sample_seed=seed,scene_seeds=scenes))[:16]
    folder=out/f'seed-{seed}';(folder/'reports').mkdir(parents=True,exist_ok=True)
    (folder/'episodes'/run_id).mkdir(parents=True,exist_ok=True)
    f.atomic_json(folder/'episodes'/run_id/'contract.json',dict(fingerprint=f.fingerprint(contract),contract=contract))
    path=folder/'reports'/f'fixture.sample{seed}.json';f.atomic_json(path,report)
    return path


class FullValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='full-validation-test-');self.root=Path(self.temp.name)
        self.reference=self.root/'reference';copy_reference(self.reference)
        self.out=self.root/'out';self.inputs=self.root/'inputs';self.inputs.mkdir()
        np.savez(self.inputs/'goals.npz',seeds=f.scene_seeds(300))
        self.head=self.root/'head.pt';self.head.write_bytes(b'fixture head, never executed')
        self.args=SimpleNamespace(out=self.out,reference=self.reference,inputs=self.inputs,head=self.head,
            workers=3,videos=2,max_new_seeds=1)
        self.commands=[]

    def tearDown(self):
        self.temp.cleanup()

    def execute(self,versions=None):
        original=f.digest
        def evaluator(cmd,folder):
            self.commands.append(cmd);seed=int(cmd[cmd.index('--sample-seeds')+1])
            config=json.loads(cmd[cmd.index('--configs')+1])
            fixture_report(self.out,seed,self.reference,config,python=(versions or {}).get(seed,'3.13.18'),workers=self.args.workers)
        with patch.object(f,'digest',side_effect=lambda p:f.h.NEW_HEAD_SHA if Path(p)==self.head else original(p)),\
             patch.object(f,'run_process',side_effect=evaluator),contextlib.redirect_stdout(io.StringIO()):
            return f.run(self.args)

    def analyze(self):
        with contextlib.redirect_stdout(io.StringIO()):return f.analyze(self.out,self.reference)

    def edit_report(self,seed,mutate):
        path=next((self.out/f'seed-{seed}/reports').glob('*.json'));r=json.loads(path.read_text())
        mutate(r);f.atomic_json(path,r)

    def test_three_calls_run_0_2_3_and_reuse_completed_batches(self):
        for seed,count in [(0,300),(2,600),(3,900)]:
            result=self.execute();self.assertEqual(result['completed_episodes'],count)
            self.assertEqual(self.commands[-1][self.commands[-1].index('--sample-seeds')+1],str(seed))
        self.assertTrue(result['official_validation_complete']);self.assertEqual(len(self.commands),3)
        result=self.execute();self.assertEqual(len(self.commands),3);self.assertTrue(result['official_validation_complete'])

    def test_partial_summary_never_claims_grade_or_official_completion(self):
        result=self.execute()
        self.assertEqual(result['status'],'partial');self.assertIsNone(result['hypothetical_validation_points'])
        self.assertIsNone(result['actual_performance_points']);self.assertEqual(result['remaining_sample_seeds'],[2,3])

    def test_all_900_and_points_are_labeled_hypothetical(self):
        self.args.max_new_seeds=3;result=self.execute()
        self.assertEqual(result['completed_episodes'],900);self.assertEqual(result['measured_summary']['mean_boxes'],2.)
        self.assertEqual(result['independent_scenes'],300)
        ci=result['mean_boxes_ci95_scene_bootstrap']
        self.assertLess(ci[0],1.9);self.assertGreater(ci[1],2.1)
        self.assertEqual(result['hypothetical_validation_points']['rounded_clipped'],16)
        self.assertIn('NOT actual',result['hypothetical_validation_points']['label'])
        self.assertIsNone(result['actual_performance_points'])

    def test_points_formula_baseline_and_clipping(self):
        for mean,points in [(1.41,10),(1.333333,9),(3.,20),(-1.,0)]:
            self.assertEqual(f.hypothetical_points(mean)['rounded_clipped'],points)

    def test_software_difference_between_completed_batches_is_preserved(self):
        self.args.max_new_seeds=3;versions={0:'3.13.18',2:'3.13.19',3:'3.13.20'}
        result=self.execute(versions)
        self.assertAlmostEqual(result['compute_ratio'],66./result['historical_baseline_agent_s'])
        self.assertTrue(result['reference_compute_under_3x'])
        for seed,version in versions.items():
            self.assertEqual(result['provenance_by_sample_seed'][str(seed)]['software']['python'],version)
        self.assertEqual(len(self.commands),3)

    def test_full_original_evaluator_arguments(self):
        self.execute();cmd=self.commands[0]
        self.assertEqual(cmd[cmd.index('-m')+1],'experiments.physical_planning.gpu_resume')
        for flag,value in [('--scenes','300'),('--horizon','1795'),('--target-count','4'),('--resolution','128'),('--workers','3'),('--split','val'),('--start-seed','100000')]:
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertIn('--resume-dir',cmd);self.assertEqual(f.scene_seeds(300)[-1],103240)

    def test_wrong_or_duplicate_scene_rejected(self):
        self.execute();self.edit_report(0,lambda r:r['episodes'][0].update(scene_seed=r['episodes'][1]['scene_seed']))
        with self.assertRaisesRegex(ValueError,'300 scenes'):self.analyze()

    def test_wrong_head_or_task_rejected(self):
        self.execute();self.edit_report(0,lambda r:r['provenance']['files'].update(readout=f.h.OLD_HEAD_SHA))
        with self.assertRaisesRegex(ValueError,'Head'):self.analyze()

    def test_journal_contract_resolution_cannot_be_changed(self):
        self.execute();p=next((self.out/'seed-0/episodes').glob('*/contract.json'));x=json.loads(p.read_text())
        x['contract']['resolution']=64;f.atomic_json(p,x)
        with self.assertRaisesRegex(ValueError,'journal contract'):self.analyze()

    def test_changed_scoring_configuration_rejected(self):
        self.execute();self.edit_report(0,lambda r:r['config']['score'].update(physics_weight=1.))
        with self.assertRaisesRegex(ValueError,'configuration'):self.analyze()

    def test_wrong_goals_and_changed_run_plan_rejected(self):
        self.execute();self.args.workers=4
        with self.assertRaisesRegex(ValueError,'plan differs'):self.execute()
        self.args.workers=3;np.savez(self.inputs/'goals.npz',seeds=f.scene_seeds(12))
        with self.assertRaisesRegex(ValueError,'300 validation scenes'):self.execute()

    def test_incomplete_batch_uses_original_resume_directory(self):
        self.execute();path=next((self.out/'seed-0/reports').glob('*.json'));path.unlink()
        result=self.execute();self.assertEqual(result['completed_episodes'],300)
        cmd=self.commands[-1];self.assertEqual(cmd[cmd.index('--sample-seeds')+1],'0')
        self.assertEqual(cmd[cmd.index('--resume-dir')+1],str(self.out/'seed-0/episodes'))

    def test_mixed_gpu_report_retains_devices_and_uses_a100_compute_assumption(self):
        self.execute()
        path=next((self.out/'seed-0/reports').glob('*.json'));report=json.loads(path.read_text())
        header=next((self.out/'seed-0/episodes').glob('*/contract.json'))
        from assignment.training.planning.journal import Journal
        from experiments.physical_planning.gpu_resume import GPUJournal
        contract=json.loads(header.read_text())['contract'];legacy=Journal(header.parent,contract)
        legacy.save(report['episodes'][0])
        current=copy.deepcopy(contract);current['provenance']['gpu_names']=['NVIDIA L4']
        flexible=GPUJournal(header.parent,current)
        for row in report['episodes'][1:]:flexible.save(row)
        report['provenance']=current['provenance'];f.atomic_json(path,report)
        result=self.analyze()
        self.assertFalse(result['same_gpu_as_reference'])
        self.assertTrue(result['reference_compute_under_3x'])
        self.assertEqual(result['compute_gpu_assumption'],'A100')
        self.assertFalse(result['gpu_time_normalization_applied'])
        self.assertAlmostEqual(result['compute_ratio'],66./result['historical_baseline_agent_s'])
        context=result['provenance_by_sample_seed']['0']
        self.assertEqual(len(context['execution_contexts']),2)
        self.assertEqual(len(context['episode_execution_contexts']),300)

    def test_untrue_report_episode_provenance_is_rejected(self):
        self.execute()
        self.edit_report(0,lambda report:report.update(execution_contexts={}))
        with self.assertRaisesRegex(ValueError,'contexts differ'):self.analyze()


if __name__=='__main__':
    unittest.main(verbosity=2)

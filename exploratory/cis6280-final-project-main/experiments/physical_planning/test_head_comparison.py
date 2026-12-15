"""CPU tests of fixed 36-episode orchestration and historical comparisons.

New outcomes below are temporary I/O fixtures, not new GPU experiment results.
No head, policy, simulator or world model is executed by this test module.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from experiments.physical_planning import head_comparison as h


def copy_reference(dest):
    bundled = h.ROOT/'reference-validation12'
    if bundled.is_dir():
        shutil.copytree(bundled,dest)
    else:
        source = h.ROOT/'physical-v1-validation12-w3-results.zip'
        with zipfile.ZipFile(source) as z:
            refs={}
            for name in z.namelist():
                if (name in ('validation12/plan.json','validation12/comparison.json')
                        or name.startswith('validation12/') and '/reports/' in name and name.endswith('.json')):
                    relative=name.removeprefix('validation12/');data=z.read(name)
                    p=dest/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
                    import hashlib
                    refs[relative]=hashlib.sha256(data).hexdigest()
        h.atomic_json(dest/'reference-provenance.json',dict(archive_sha256=h.REFERENCE_SHA,files=refs))


def write_reports(out,reference,config,changed=True,delta=0):
    folder=out/'hybrid16/reports';folder.mkdir(parents=True,exist_ok=True)
    for p in (reference/'hybrid16/reports').glob('*.json'):
        report=json.loads(p.read_text());report['config']=config
        report['provenance']['files']['readout']=h.NEW_HEAD_SHA
        if changed:report['provenance']['software']['python']='3.13.18'
        for e in report['episodes']:
            assert e['max_placed']+delta <= 4
            e['max_placed']+=delta
        report['summary']['mean_max_placed']=float(np.mean([e['max_placed'] for e in report['episodes']]))
        h.atomic_json(folder/p.name,report)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='head-comparison-fixture-')
        self.root=Path(self.temp.name);self.reference=self.root/'reference'
        copy_reference(self.reference)
        self.out=self.root/'run';self.out.mkdir()
        self.head=self.root/'head.pt';self.head.write_bytes(b'fake head for orchestration test only')
        self.config=h.methods(self.head)['hybrid16']['config']
        self.inputs=self.root/'inputs';self.inputs.mkdir();np.savez(self.inputs/'goals.npz',seeds=h.scene_seeds(12))
        self.plan=dict(scene_seeds=h.scene_seeds(12),sample_seeds=h.SEEDS,config=self.config,
            head_sha256=h.NEW_HEAD_SHA,new_episodes=36,workers=3,videos=2,
            reference_archive_sha256=h.REFERENCE_SHA,task=dict(target_count=4,horizon=1795,resolution=128))
        h.atomic_json(self.out/'plan.json',self.plan)
        self.args=SimpleNamespace(reference=self.reference,head=self.head,inputs=self.inputs,out=self.out,workers=3,videos=2)

    def tearDown(self):
        self.temp.cleanup()

    def analyze(self):
        with contextlib.redirect_stdout(io.StringIO()):return h.analyze(self.out,self.reference)

    def edit_all(self,change):
        for p in (self.out/'hybrid16/reports').glob('*.json'):
            value=json.loads(p.read_text());change(value);h.atomic_json(p,value)

    def test_changed_python_discloses_no_formal_compute(self):
        write_reports(self.out,self.reference,self.config)
        result=self.analyze()
        self.assertFalse(result['strict_compute_compatible']);self.assertIsNone(result['compute_ratio'])
        self.assertIsNone(result['within_3x_cap']);self.assertIn('software.python',result['context_differences'])
        self.assertEqual(result['new_episodes'],36)
        self.assertEqual(result['paired_new_vs_reference']['one_shard_hybrid']['ci95'],[0.,0.])

    def test_matching_context_allows_original_compute_definition(self):
        write_reports(self.out,self.reference,self.config,changed=False)
        result=self.analyze();self.assertTrue(result['strict_compute_compatible'])
        expected=result['methods']['five_shard_hybrid']['mean_agent_s']/result['methods']['visual_reference']['mean_agent_s']
        self.assertAlmostEqual(result['compute_ratio'],expected)

    def test_known_paired_scene_difference(self):
        write_reports(self.out,self.reference,self.config,delta=1)
        result=self.analyze();interval=result['paired_new_vs_reference']['one_shard_hybrid']
        self.assertEqual(interval['delta_mean_boxes'],1.);self.assertEqual(interval['ci95'],[1.,1.])
        self.assertEqual(interval['independent_scenes'],12)

    def test_wrong_head_rejected(self):
        write_reports(self.out,self.reference,self.config)
        self.edit_all(lambda r:r['provenance']['files'].update(readout=h.OLD_HEAD_SHA))
        with self.assertRaisesRegex(ValueError,'checkpoint'):self.analyze()

    def test_changed_core_or_score_rejected(self):
        write_reports(self.out,self.reference,self.config)
        self.edit_all(lambda r:r['provenance']['code'].update({'assignment/training/planning/physical.py':'changed'}))
        with self.assertRaisesRegex(ValueError,'Core'):self.analyze()
        write_reports(self.out,self.reference,self.config)
        self.edit_all(lambda r:r['config']['score'].update(physics_weight=1.))
        with self.assertRaisesRegex(ValueError,'configuration'):self.analyze()

    def test_mixed_new_cohort_software_rejected(self):
        write_reports(self.out,self.reference,self.config)
        p=next((self.out/'hybrid16/reports').glob('*.json'));r=json.loads(p.read_text())
        r['provenance']['software']['python']='other';h.atomic_json(p,r)
        with self.assertRaisesRegex(ValueError,'mixes'):self.analyze()

    def test_scene_seed_and_horizon_drift_rejected(self):
        write_reports(self.out,self.reference,self.config)
        self.edit_all(lambda r:r['episodes'][0].update(scene_seed=0))
        with self.assertRaisesRegex(ValueError,'scenes'):self.analyze()
        write_reports(self.out,self.reference,self.config)
        self.edit_all(lambda r:r['task'].update(horizon=100))
        with self.assertRaisesRegex(ValueError,'task'):self.analyze()

    def test_reference_tampering_rejected(self):
        p=self.reference/'plan.json';v=json.loads(p.read_text());v['workers']=9;h.atomic_json(p,v)
        with self.assertRaisesRegex(ValueError,'reference content'):h.references(self.reference)

    def digest_patch(self):
        original=h.digest
        return patch.object(h,'digest',side_effect=lambda p:h.NEW_HEAD_SHA if Path(p)==self.head else original(p))

    def test_completed_run_does_not_launch_any_evaluator(self):
        write_reports(self.out,self.reference,self.config)
        with self.digest_patch(),patch.object(h.subprocess,'Popen',side_effect=AssertionError('Unexpected rerun')),contextlib.redirect_stdout(io.StringIO()):
            result=h.run(self.args)
        self.assertEqual(result['new_episodes'],36)

    def test_only_new_hybrid_full_task_command(self):
        captured=[]
        def launch(cmd,**kwargs):
            captured.append(cmd);write_reports(self.out,self.reference,self.config)
            return SimpleNamespace(stdout=iter(['fixture evaluator completed\n']),pid=1,wait=lambda **kw:0)
        with self.digest_patch(),patch.object(h.subprocess,'Popen',side_effect=launch),contextlib.redirect_stdout(io.StringIO()):
            h.run(self.args)
        self.assertEqual(len(captured),1);cmd=captured[0]
        self.assertEqual(cmd[cmd.index('-m')+1],'assignment.training.planning.evaluate')
        for flag,value in [('--scenes','12'),('--horizon','1795'),('--workers','3'),('--target-count','4'),('--resolution','128')]:
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertEqual(cmd[cmd.index('--sample-seeds')+1:cmd.index('--workers')],['0','2','3'])
        self.assertIn('--resume-dir',cmd)
        self.assertEqual(json.loads(cmd[cmd.index('--configs')+1])['readout_path'],str(self.head))

    def test_changed_run_plan_or_wrong_input_head_rejected(self):
        self.args.workers=4
        with self.digest_patch(),self.assertRaisesRegex(ValueError,'different plan'):h.run(self.args)
        self.args.workers=3
        with self.assertRaisesRegex(ValueError,'five-shard head'):h.run(self.args)


if __name__=='__main__':
    unittest.main(verbosity=2)

"""CPU tests of legacy partial-run upgrades and mixed-GPU provenance."""
import contextlib
import copy
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from assignment.training.planning import journal as j
from assignment.training.planning import evaluate
from experiments.physical_planning import gpu_resume as g


class GPUResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'episodes'
        self.contract = dict(kind='goal',config={'score':.5},scene_seeds=[11,12,13],
            sample_seed=0,task={'horizon':1795},resolution=128,videos=2,
            provenance=dict(files={'policy':'abc','readout':'def'},code={'agent.py':'abc'},
                software={'python':'3.13.18','cuda':'13.0'},gpu_names=['A100'],gpus=[0],workers=3))
        self.old = j.Journal(self.path, self.contract)
        self.old.save(self.row(11))
        self.header_bytes = (self.path/'contract.json').read_bytes()
        self.row_bytes = (self.path/'episode-11.json').read_bytes()

    def tearDown(self):
        self.temp.cleanup()

    def row(self, seed):
        return dict(scene_seed=seed,max_placed=2,agent_s=66.,steps=1795)

    def on_gpu(self, name, ids=None):
        contract = copy.deepcopy(self.contract)
        contract['provenance'].update(gpu_names=[name],gpus=[0] if ids is None else ids)
        return contract

    def test_legacy_partial_a100_to_l4_to_h100_preserves_bytes_and_actual_devices(self):
        g.GPUJournal(self.path,self.on_gpu('L4')).save(self.row(12))
        latest = g.GPUJournal(self.path,self.on_gpu('H100'))
        latest.save(self.row(13))
        self.assertEqual(set(latest.load()),{11,12,13})
        self.assertEqual((self.path/'contract.json').read_bytes(),self.header_bytes)
        self.assertEqual((self.path/'episode-11.json').read_bytes(),self.row_bytes)
        details = g.execution_contexts(self.path,[self.row(s) for s in [11,12,13]])
        for seed,gpu in [(11,'A100'),(12,'L4'),(13,'H100')]:
            key = details['episode_execution_contexts'][str(seed)]
            self.assertEqual(details['execution_contexts'][key]['gpu_names'],[gpu])

    def test_collect_only_submits_unsaved_episodes_on_another_gpu(self):
        journal = g.GPUJournal(self.path,self.on_gpu('L4'))
        jobs = [(None,None,None,None,s) for s in [11,12,13]]
        with ThreadPoolExecutor(2) as pool,patch.object(evaluate,'run_episode',side_effect=lambda job:self.row(job[4])) as worker,contextlib.redirect_stdout(io.StringIO()):
            rows = j.collect(pool,jobs,journal)
        self.assertEqual([r['scene_seed'] for r in rows],[11,12,13])
        self.assertEqual(sorted(call.args[0][4] for call in worker.call_args_list),[12,13])
        with ThreadPoolExecutor(2) as pool,patch.object(evaluate,'run_episode') as worker,contextlib.redirect_stdout(io.StringIO()):
            j.collect(pool,jobs,g.GPUJournal(self.path,self.on_gpu('H100')))
        worker.assert_not_called()

    def test_non_gpu_changes_still_rejected(self):
        for field in ('files','code','software','workers','task','config','scene_seeds','sample_seed','resolution','videos'):
            contract = self.on_gpu('L4')
            if field in ('files','code','software'):
                contract['provenance'][field]['changed']='value'
            elif field=='workers':contract['provenance']['workers']=4
            else:contract[field]='changed'
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'only GPU'):
                g.GPUJournal(self.path,contract)

    def test_device_ids_can_change(self):
        journal = g.GPUJournal(self.path,self.on_gpu('H100',[1]))
        journal.save(self.row(12))
        contexts = g.execution_contexts(self.path,[self.row(11),self.row(12)])
        self.assertIn([1],[c['gpus'] for c in contexts['execution_contexts'].values()])

    def test_tampered_legacy_episode_is_rejected(self):
        path=self.path/'episode-11.json';record=json.loads(path.read_text())
        record['episode']['max_placed']=4;j.atomic_json(path,record)
        with self.assertRaisesRegex(ValueError,'Invalid resume record'):
            g.GPUJournal(self.path,self.on_gpu('L4')).load()

    def test_tampered_execution_context_is_rejected(self):
        journal=g.GPUJournal(self.path,self.on_gpu('L4'));journal.save(self.row(12))
        path=next((self.path/'execution-contexts').glob('*.json'));context=json.loads(path.read_text())
        context['gpu_names']=['A100'];j.atomic_json(path,context)
        with self.assertRaisesRegex(ValueError,'context hash'):
            journal.load()

    def test_changed_contract_fingerprint_is_rejected(self):
        path=self.path/'contract.json';header=json.loads(path.read_text())
        header['contract']['videos']=3;j.atomic_json(path,header)
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            g.GPUJournal(self.path,self.on_gpu('L4'))

    def test_report_cannot_change_original_measurements(self):
        with self.assertRaisesRegex(ValueError,'differs from original'):
            g.execution_contexts(self.path,[dict(self.row(11),agent_s=1.)])

    def test_wrapper_uses_original_evaluator_and_attaches_episode_contexts(self):
        out=Path(self.temp.name)/'reports';out.mkdir()
        original_class=j.Journal
        def original_evaluator():
            journal=j.Journal(self.path,self.on_gpu('L4'))
            journal.save(self.row(12));journal.save(self.row(13))
            j.atomic_json(out/'report.json',dict(resume_contract=journal.fingerprint,
                provenance=self.on_gpu('L4')['provenance'],episodes=[self.row(s) for s in [11,12,13]]))
        with patch.object(evaluate,'main',side_effect=original_evaluator) as main,patch.object(sys,'argv',['gpu_resume','--out-dir',str(out)]):
            g.main()
        main.assert_called_once();self.assertIs(j.Journal,original_class)
        report=json.loads((out/'report.json').read_text())
        self.assertEqual(report['resume_policy'],g.POLICY)
        self.assertEqual(len(report['execution_contexts']),2)
        self.assertEqual((self.path/'contract.json').read_bytes(),self.header_bytes)

    def test_real_evaluator_main_resumes_legacy_rows_through_adapter(self):
        from experiments.physical_planning.benchmark import scene_seeds
        scenes=scene_seeds(3);contract=copy.deepcopy(self.contract)
        contract.update(scene_seeds=scenes,task=dict(target_count=4,horizon=1795,terminate_on_ground=False))
        run_id=j.fingerprint(dict(kind='goal',config=contract['config'],sample_seed=0,scene_seeds=scenes))[:16]
        folder=Path(self.temp.name)/'real-main';journal_path=folder/'episodes'/run_id
        old=j.Journal(journal_path,contract)
        def row(seed):
            return dict(self.row(seed),success=False,grasp_steps=0,lifted_steps=0,ground_falls=0,final_count=0)
        old.save(row(scenes[0]));original_record=(journal_path/f'episode-{scenes[0]}.json').read_bytes()
        provenance=copy.deepcopy(contract['provenance']);provenance['gpu_names']=['L4']
        argv=['gpu_resume','policy.pt','--world-model','world-model.pt','--kind','goal','--goals','goals.npz',
            '--configs',json.dumps(contract['config']),'--scenes','3','--workers','3','--videos','2',
            '--out-dir',str(folder/'reports'),'--resume-dir',str(folder/'episodes')]
        with patch.object(sys,'argv',argv),patch.object(j,'provenance',return_value=provenance),\
             patch.object(evaluate,'ProcessPoolExecutor',side_effect=lambda *a,**kw:ThreadPoolExecutor(a[0])),\
             patch.object(evaluate,'run_episode',side_effect=lambda job:row(job[4])) as worker,\
             patch.object(evaluate,'code_version',return_value=None),contextlib.redirect_stdout(io.StringIO()):
            g.main()
        self.assertEqual(worker.call_count,2)
        self.assertEqual((journal_path/f'episode-{scenes[0]}.json').read_bytes(),original_record)
        report=json.loads(next((folder/'reports').glob('*.json')).read_text())
        self.assertEqual(report['summary']['episodes'],3)
        self.assertEqual(report['provenance']['gpu_names'],['L4'])
        self.assertEqual(len(report['execution_contexts']),2)


if __name__=='__main__':
    unittest.main(verbosity=2)

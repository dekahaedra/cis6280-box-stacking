"""CPU semantics and integration tests; no live simulator/GPU required."""
import copy
import io
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assignment.training.planning.physical import PhysicalScore, ScoreConfig, PhysicalPlanningAgent
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.journal import Journal, atomic_json, collect, fingerprint
from experiments.physical_readout.readout import PERM_INDEX, PAIRS
from experiments.physical_planning.benchmark import methods, paired_interval, analyze


def scene(kind='tower'):
    """Scaled v1 output, exact binary certainty represented by large logits."""
    y = torch.zeros(59)
    obj = y[3:47].reshape(4, 11)
    obj[:, 3:6] = .25
    obj[:, 8:] = -30
    y[47:] = -30
    if kind == 'tower':
        obj[:, 2] = torch.arange(4)*.5+.25
        obj[0, 8] = 30
        for i in range(3):
            y[47+PAIRS.index((i, i+1))] = 30
    elif kind == 'separate':
        obj[:, 0:2] = torch.tensor([[-.3, -.3], [-.3, .3], [.3, -.3], [.3, .3]])
        obj[:, 2] = .25
        obj[:, 8] = 30
    else:
        raise ValueError(kind)
    return y


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = type('Cfg', (), {'context': 3})()
        self.register_buffer('constant', torch.zeros(1))
        self.acts = []
    def encode(self, frames):
        value = frames.float().mean((-3, -2, -1))/255
        return value[..., None].expand(-1, -1, 192)
    def action_encoder(self, acts):
        self.acts.append(acts.clone())
        return acts
    def rollout(self, real, acts, steps):
        self.real = real.clone()
        increment = acts[:, -steps:].mean(-1, keepdim=True)*.01
        return real[:, -1:]+increment.cumsum(1).expand(-1, -1, 192)


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = type('Cfg', (), {'context': 1, 'horizon': 4})()
        self.register_buffer('constant', torch.zeros(1))
    def sample(self, z, steps, n_steps, lag, generator):
        return torch.randn(len(z), steps, 125, generator=generator)*.2+z.mean((1, 2))[:, None, None]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_connected_tower_not_side_by_side(self):
        score = PhysicalScore()
        tower, apart = score(scene('tower')), score(scene('separate'))
        self.assertGreater(float(tower['count']), 3.8)
        self.assertLess(float(apart['count']), 1.01)
        self.assertGreater(float(tower['quality']), float(apart['quality'])+2)

    def test_all_joint_permutations_invariant(self):
        score = PhysicalScore()
        y = scene()
        expected = score(y)
        for ids in PERM_INDEX:
            result = score(y[ids])
            for k in expected:
                torch.testing.assert_close(result[k], expected[k])

    def test_unsupported_cycles_and_wrong_height_do_not_create_tower(self):
        y = scene('separate')
        y[47:] = 30  # all-to-all hallucinated graph at equal heights
        self.assertLess(float(PhysicalScore()(y)['count']), 1.01)
        y[3:47].reshape(4, 11)[:, 8] = -30
        self.assertLess(float(PhysicalScore()(y)['count']), .001)

    def test_release_and_geometry_gates(self):
        score = PhysicalScore()
        y = scene()
        released = float(score(y)['quality'])
        y[3:47].reshape(4, 11)[:, 9] = 30
        self.assertLess(float(score(y)['quality']), .001)
        y = scene(); y[3:47].reshape(4, 11)[1:, 0] = 10  # metre away, unsupported
        self.assertLess(float(score(y)['count']), 1.01)
        self.assertGreater(released, 3)

    def test_multiple_root_bridge_is_one_component(self):
        y = scene('separate')
        obj = y[3:47].reshape(4, 11)
        obj[:, :2] = 0
        obj[0, 0], obj[1, 0] = -.25, .25
        obj[2, 2], obj[2, 3], obj[2, 8] = .75, .5, -30
        obj[3, 0] = 10
        for i in (0, 1):
            y[47+PAIRS.index((i, 2))] = 30
        self.assertGreater(float(PhysicalScore()(y)['count']), 2.8)

    def test_binary_limit_matches_course_tower_over_2048_support_release_cases(self):
        from assignment.training.data.signals import tower
        ys, expected = [], []
        pairs = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for root_bits in range(4):
            for edge_bits in range(32):
                for held_bits in range(16):
                    y = scene('separate')
                    obj = y[3:47].reshape(4, 11)
                    obj[:, :3] = torch.tensor([[-.25, 0, .25], [.25, 0, .25], [0, 0, .75], [0, 0, 1.25]])
                    obj[:, 8:] = -100
                    y[47:] = -100
                    roots = np.array([bool(root_bits & 1), bool(root_bits & 2), False, False])
                    held = np.array([bool(held_bits & (1<<i)) for i in range(4)])
                    obj[:, 8] = torch.tensor(np.where(roots, 100, -100))
                    obj[:, 9] = torch.tensor(np.where(held, 100, -100))
                    graph = np.zeros((4, 4), bool)
                    for k, (i, j) in enumerate(pairs):
                        if edge_bits & (1<<k):
                            graph[i, j] = True; y[47+PAIRS.index((i, j))] = 100
                    center, extent = obj[:, :3].numpy()*.1, obj[:, 3:6].numpy()*.1
                    center += [.16, 0, 0]
                    row = dict(object_bounds=np.stack([center-extent, center+extent], 1),
                               object_table_support=roots, object_hand_contacts=held,
                               object_ground_contacts=np.zeros(4, bool), object_support=graph)
                    expected.append(int(tower(row, (.16, 0), .085)[0].sum()))
                    ys.append(y)
        scorer = PhysicalScore(ScoreConfig(use_edge_geometry=False, height_weight=0,
                                            motion_weight=0, zone_tolerance_m=.001))
        result = scorer(torch.stack(ys))['count']
        np.testing.assert_allclose(result.numpy(), expected, atol=1e-5)

    def test_unused_ground_and_hand_anchor_do_not_change_score(self):
        y = scene()
        before = PhysicalScore()(y)
        y[:3] = 1000
        y[3:47].reshape(4, 11)[:, 10] = 1000
        after = PhysicalScore()(y)
        for key in before:
            torch.testing.assert_close(before[key], after[key])

    def test_scores_batched_finite_and_bounded(self):
        y = torch.randn(16, 16, 59)
        result = PhysicalScore()(y)
        self.assertEqual(result['quality'].shape, (16, 16))
        for x in result.values():
            self.assertTrue(torch.isfinite(x).all())
        self.assertLessEqual(float(result['count'].max()), 4)

    def test_trust_region_and_zero_weight(self):
        future = torch.stack([scene('separate'), scene()])[:, None].expand(-1, 4, -1)
        current = scene('separate')
        distance = torch.tensor([1., 2.])
        cost, details = PhysicalScore().rank(distance, torch.tensor(1.), future, current)
        self.assertEqual(int(cost.argmin()), 0)  # visually ineligible candidate
        self.assertFalse(bool(details['eligible'][1]))
        zero = PhysicalScore(ScoreConfig(physics_weight=0))
        cost, _ = zero.rank(distance, torch.tensor(1.), future*torch.nan, current)
        self.assertEqual(int(cost.argmin()), int(distance.argmin()))

    def test_physics_can_change_an_eligible_choice_and_nan_falls_back(self):
        future = torch.stack([scene('separate'), scene()])[:, None].expand(-1, 4, -1).clone()
        distance = torch.tensor([1., 1.1])
        scorer = PhysicalScore()
        cost, _ = scorer.rank(distance, torch.tensor(1.), future, scene('separate'))
        self.assertEqual(int(cost.argmin()), 1)
        future[1] = torch.nan
        cost, _ = scorer.rank(distance, torch.tensor(1.), future, scene('separate'))
        self.assertEqual(int(cost.argmin()), 0)
        cost, _ = scorer.rank(distance, torch.tensor(1.), future*torch.nan, scene('separate'))
        self.assertEqual(int(cost.argmin()), 0)

    def test_preservation_and_persistence(self):
        steady = scene('tower').expand(8, -1).clone()
        spike = scene('separate').expand(8, -1).clone(); spike[-1] = scene('tower')
        cost, _ = PhysicalScore().rank(torch.zeros(2), torch.tensor(1.), torch.stack([steady, spike]), scene('tower'))
        self.assertLess(float(cost[0]), float(cost[1]))

    def mock_agents(self, ranking='latent', execute=1, physics_weight=0):
        info = dict(encoder='fake.pt', z_mean=[0.]*192, z_std=[1.]*192,
                    action_mean=[0.]*125, action_std=[1.]*125)
        p = patch('assignment.training.planning.agent.load_policy', side_effect=lambda *a:(TinyPolicy(), info))
        q = patch('assignment.training.training.jepa.load_model', side_effect=lambda *a:(TinyEncoder(), {}))
        exists = patch('assignment.training.planning.agent.Path.exists', return_value=True)
        with p, q, exists:
            base = GoalPlanningAgent('fake-policy', 'cpu', candidates=4, generate=4, execute=execute)
            new = PhysicalPlanningAgent('fake-policy', 'cpu', candidates=4, generate=4,
                                        execute=execute, ranking=ranking, readout_path='fake-head',
                                        score={'physics_weight': physics_weight})
        return base, new

    def test_latent_and_zero_hybrid_match_original_over_multiple_steps(self):
        goals = np.stack([np.full((8, 8, 3), 100, np.uint8), np.full((8, 8, 3), 200, np.uint8)])
        for ranking in ('latent', 'hybrid'):
            for execute in (1, 2):
                a, b = self.mock_agents(ranking, execute)
                first = np.zeros((8, 8, 3), np.uint8)
                a.reset(goals, first, 6280); b.reset(goals, first, 6280)
                for i in range(12):
                    frame = np.full((8, 8, 3), i*10, np.uint8)
                    np.testing.assert_array_equal(a.step(frame), b.step(frame))
                    self.assertEqual(a.index, b.index)
                for x, y in zip(a.encoder.acts, b.encoder.acts):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_unranked_does_not_call_world_model(self):
        a, b = self.mock_agents('first')
        first = np.zeros((8, 8, 3), np.uint8)
        b.reset(first[None], first, 1)
        action = b.step(first)
        self.assertEqual(action.shape, (5, 25))
        self.assertEqual(len(b.encoder.acts), 0)

    def test_hybrid_readout_uses_causal_real_prefix_and_imagined_future(self):
        from experiments.physical_readout.readout import CHECKPOINT_SHA
        class Spy(nn.Module):
            def __init__(self):
                super().__init__(); self.calls = []
            def predict_sequence(self, latents, history=None):
                self.calls.append((latents.clone(), None if history is None else history.clone()))
                return scene().expand(latents.shape[0], latents.shape[1], -1).clone()
        spy = Spy()
        meta = {'contract': {'provenance': {'checkpoint_sha256': CHECKPOINT_SHA}}}
        with patch('assignment.training.planning.physical.load_readout', return_value=(spy, meta)), \
             patch('assignment.training.planning.physical.sha256', return_value=CHECKPOINT_SHA):
            _, agent = self.mock_agents('hybrid', physics_weight=.5)
        first = np.zeros((8, 8, 3), np.uint8)
        agent.reset(np.full((1, 8, 8, 3), 200, np.uint8), first, 6280)
        for i in range(4):
            agent.step(np.full((8, 8, 3), i*10, np.uint8))
            future, history = spy.calls[-2]
            current, no_history = spy.calls[-1]
            self.assertIsNone(no_history)
            self.assertEqual(future.shape, (4, 4, 192))
            torch.testing.assert_close(history, agent.encoder.real[:, -2:])
            torch.testing.assert_close(current, agent.encoder.real[:1])

    def test_analysis_compute_contract_and_method_population(self):
        def fake_row(seed, boxes):
            return dict(scene_seed=seed, max_placed=boxes, success=False, agent_s=2., seconds=3.)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = dict(methods=['latent16', 'hybrid16'], sample_seeds=[0], scene_seeds=[2, 3], official_validation=False)
            atomic_json(root/'plan.json', plan)
            provenance = dict(files={'policy':'p', 'world_model':'w', 'goals':'g'},
                              gpu_names=['L4'], workers=1, software={'torch':'test'}, code={})
            for name in plan['methods']:
                d = root/name/'reports';d.mkdir(parents=True)
                atomic_json(d/'r.json', dict(task=dict(target_count=4, horizon=1795, terminate_on_ground=False),
                    sample_seed=0, provenance=provenance, episodes=[fake_row(s, 2 if name=='hybrid16' else 1) for s in (2, 3)]))
            result = analyze(root)
            self.assertEqual(result['methods']['hybrid16']['compute_ratio'], 1)
            self.assertEqual(result['methods']['hybrid16']['paired_vs_latent']['delta_mean_boxes'], 1)
            p = root/'hybrid16/reports/r.json'; bad=json.loads(p.read_text());bad['provenance']['gpu_names']=['A100']
            atomic_json(p, bad)
            with self.assertRaisesRegex(ValueError, 'identical GPU'):
                analyze(root)

    def test_journal_resume_contract_and_record_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            j = Journal(temp, {'scene_seeds':[2, 3], 'sample_seed':0})
            j.save({'scene_seed':2, 'max_placed':1})
            self.assertEqual(j.load()[2]['max_placed'], 1)
            with self.assertRaisesRegex(ValueError, 'Resume rejected'):
                Journal(temp, {'scene_seeds':[2, 3], 'sample_seed':1})
            path = Path(temp)/'episode-2.json'
            a = json.loads(path.read_text()); a['episode']['max_placed'] = 4
            path.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, 'Invalid resume'):
                j.load()

    def test_collect_skips_saved_and_retains_scene_order(self):
        with tempfile.TemporaryDirectory() as temp:
            j = Journal(temp, {'scene_seeds':[2, 3]})
            j.save({'scene_seed':2, 'max_placed':1})
            jobs = [(None, None, None, None, s) for s in (2, 3)]
            fake = lambda job: dict(scene_seed=job[4], max_placed=2, agent_s=1)
            with patch('assignment.training.planning.evaluate.run_episode', side_effect=fake) as called:
                with ThreadPoolExecutor(2) as pool:
                    rows = collect(pool, jobs, j)
                self.assertEqual(called.call_count, 1)
                self.assertEqual([r['scene_seed'] for r in rows], [2, 3])

    def test_local_writer_lock_prevents_duplicate_live_run(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Journal(temp, {'scene_seeds':[1]}), Journal(temp, {'scene_seeds':[1]})
            with a.writer():
                with self.assertRaisesRegex(RuntimeError, 'Another evaluator'):
                    with b.writer():
                        pass
            with b.writer():
                pass  # release allows a later genuine resume

    def test_official_evaluator_cli_writes_reports_and_resumes_without_replaying(self):
        from assignment.training.planning import evaluate as ev
        class Pool(ThreadPoolExecutor):
            def __init__(self, workers, **kwargs):
                super().__init__(max_workers=workers)
        def fake_episode(job):
            seed = job[4]
            assert job[5] == dict(target_count=4, horizon=1795, terminate_on_ground=False)
            assert job[6] == 128
            return dict(scene_seed=seed, max_placed=seed%3, success=False,
                        grasp_steps=1, lifted_steps=5, steps=1795, ground_falls=0,
                        agent_s=1., seconds=2.)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = ['evaluate', str(root/'policy.pt'), '--kind', 'goal', '--goals', str(root/'goals.npz'),
                    '--world-model', str(root/'wm.pt'), '--configs', '{"planner":"physical","ranking":"first"}',
                    '--scenes', '2', '--sample-seeds', '0', '2', '3', '--workers', '2',
                    '--out-dir', str(root/'reports'), '--resume-dir', str(root/'journal')]
            with patch.object(sys, 'argv', argv), patch.object(ev, 'ProcessPoolExecutor', Pool), \
                 patch.object(ev.mp, 'get_context', return_value=SimpleNamespace(Value=lambda *a:None)), \
                 patch.object(ev, 'run_episode', side_effect=fake_episode) as called, \
                 patch('assignment.training.planning.journal.provenance', return_value={'gpu_names':['test']}):
                ev.main()
                self.assertEqual(called.call_count, 6)
                ev.main()
                self.assertEqual(called.call_count, 6)
            reports = list((root/'reports').glob('*.json'))
            self.assertEqual(len(reports), 3)
            for p in reports:
                report = json.loads(p.read_text())
                self.assertEqual([r['scene_seed'] for r in report['episodes']], [100035, 100038])
                self.assertEqual(report['summary']['mean_max_placed'],
                                 np.mean([s%3 for s in (100035, 100038)]))
                self.assertEqual(report['sample_seed'] in (0, 2, 3), True)

    def test_official_summary_matches_manual_metrics(self):
        from assignment.training.planning.evaluate import summarize
        rows = [dict(max_placed=k, success=k==4, grasp_steps=1, lifted_steps=5,
                     steps=100, ground_falls=0) for k in (0, 1, 2, 4)]
        out = summarize(rows, 4)
        self.assertEqual(out['success'], .25)
        self.assertEqual(out['reached']['placed>=2'], .5)
        self.assertEqual(out['max_placed_hist'], {'0':1, '1':1, '2':1, '4':1})

    def test_scene_bootstrap_clusters_sampler_seeds(self):
        a = [dict(sample_seed=k, scene_seed=s, max_placed=2) for k in (0, 2, 3) for s in (1, 2)]
        b = [dict(r, max_placed=1) for r in a]
        result = paired_interval(a, b)
        self.assertEqual(result['independent_scenes'], 2)
        self.assertEqual(result['delta_mean_boxes'], 1)
        self.assertEqual(result['ci95'], [1., 1.])

    def test_pinned_input_download_checksums_and_persistent_reuse(self):
        from experiments.physical_planning import inputs
        data = {'world-model.pt':b'world', 'policy.pt':b'policy', 'goals.npz':b'goals'}
        files = {name:dict(repo='test/repo',revision='pinned-revision',kind='models',filename=name,
                          sha256=None if name=='policy.pt' else hashlib.sha256(content).hexdigest())
                 for name,content in data.items()}
        def response(url, **kwargs):
            self.assertIn('pinned-revision',url)
            if '/api/models/' in url:
                payload={'siblings':[{'rfilename':'policy.pt','lfs':{'sha256':hashlib.sha256(data['policy.pt']).hexdigest()}}]}
                return io.BytesIO(json.dumps(payload).encode())
            return io.BytesIO(data[url.rsplit('/',1)[-1]])
        with tempfile.TemporaryDirectory() as temp, patch.dict(inputs.FILES, files, clear=True):
            root=Path(temp)
            with patch.object(inputs.urllib.request, 'urlopen', side_effect=response) as net:
                result=inputs.prepare(root/'local',root/'persistent')
                self.assertEqual(net.call_count,4)
                first=result
            with patch.object(inputs.urllib.request,'urlopen',side_effect=AssertionError('Unexpected network')):
                result=inputs.prepare(root/'local2',root/'persistent')
                self.assertEqual(first,result)
            for name,content in data.items():
                self.assertEqual((root/'local2'/name).read_bytes(),content)


if __name__ == '__main__':
    unittest.main(verbosity=2)

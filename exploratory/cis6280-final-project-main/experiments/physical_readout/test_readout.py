"""CPU contract/integration tests; no external writes and no full pilot training."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import readout as r


def examples():
    rng = np.random.default_rng(19)
    result = []
    for split, seed in [('train', 1), ('train', 2), ('val', 3), ('test', 4)]:
        n, m = 25, 21
        z = rng.normal(size=(n, 192)).astype(np.float32)
        y = rng.normal(size=(n, 59)).astype(np.float32)
        y[:, r.NONNEG] = np.abs(y[:, r.NONNEG])*.1
        y[:, r.BINARY] = rng.integers(0, 2, (n, 24))
        result.append(dict(latents=z, structured_targets=y, policy_length=m,
            policy_transition_mask=np.arange(n) < m-1,
            observation_policy_domain=np.arange(n) < m,
            actions_normalized=rng.normal(size=(n, 125)).astype(np.float32),
            policy_window_start=np.arange(m-18),
            record=dict(split=split, scene_seed=seed, episode_id=str(seed))))
    return result


def cache_fixture(root):
    root = Path(root)
    config = dict(schema_id=r.SCHEMA_ID, schema_sha256=r.SCHEMA_SHA,
                  encoder={'checkpoint_sha256': r.CHECKPOINT_SHA}, encoder_state_sha256=r.ENCODER_SHA)
    (root/'config.json').write_text(json.dumps(config))
    (root/'train-statistics.json').write_text('{}')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    counts, records = {'train': 0, 'val': 0, 'test': 0}, []
    for seed in range(100):
        b = int(hashlib.sha256(f'stacking-split-v1/{seed}'.encode()).hexdigest(), 16) % 100
        split = 'train' if b < 80 else 'val' if b < 90 else 'test'
        if counts[split] >= (2 if split == 'train' else 1):
            continue
        counts[split] += 1
        e = examples()[0]
        e.pop('record'); e.pop('policy_length')
        e['raw_observation_step'] = np.arange(25, dtype=np.int32)*5
        e['agent_action_mask'] = e['raw_observation_step'][:, None]+np.arange(5) < 102
        e['action_valid_mask'] = e['raw_observation_step'][:, None]+np.arange(5) < 120
        e['next_row_index'] = np.r_[np.arange(1, 25), -1].astype(np.int32)
        path = root/f'episode-{seed}.npz'
        np.savez_compressed(path, **e)
        records.append(dict(scene_seed=seed, episode_id=str(seed), split=split,
            cache_file=path.name, cache_bytes=path.stat().st_size, cache_sha256=r.sha256(path),
            config_sha256=config_hash, observations=25, control_steps=102))
        if len(records) == 4:
            break
    manifest = dict(status='verified_complete', config_sha256=config_hash,
                    encoder_state_sha256_after=r.ENCODER_SHA, episodes=records, splits=counts)
    (root/'manifest.json').write_text(json.dumps(manifest))
    return manifest


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_joint_object_graph_permutation(self):
        y = torch.arange(59.)[None, None].expand(2, 3, -1).clone()
        p = (2, 0, 3, 1)
        ids = r.PERM_INDEX[r.PERMUTATIONS.index(p)]
        permuted = y[..., ids]
        for i, j in r.PAIRS:
            self.assertEqual(float(permuted[0, 0, 47+r.PAIRS.index((i, j))]),
                             float(y[0, 0, 47+r.PAIRS.index((p[i], p[j]))]))
        o = r.Objective(np.ones(59))
        aligned, _ = o.align(permuted, y, torch.ones(2, 3, dtype=torch.bool), geometry_only=True)
        torch.testing.assert_close(aligned, permuted)
        # A slot swap at only one time cannot be matched away frame by frame.
        changed = permuted.clone()
        changed[:, 1] = y[:, 1]
        matched, _ = o.align(changed, y, torch.ones(2, 3, dtype=torch.bool), geometry_only=True)
        self.assertGreater(float((matched-changed).abs().sum()), 0)

    def test_temporal_causality_and_nonnegative_outputs(self):
        stats = r.fit_statistics(examples())
        model = r.PhysicalReadout(stats, 16).eval()
        z = torch.randn(2, 9, 192)
        a = model(z)
        z[:, 6:] += 10
        b = model(z)
        torch.testing.assert_close(a[:, :4], b[:, :4])
        self.assertTrue((a[..., r.NONNEG] >= 0).all())
        # Startup and explicit history must agree with direct context use.
        full = torch.randn(2, 8, 192)
        direct = model.calibrated_logits(model(full))
        helper = model.predict_sequence(full[:, 2:], full[:, :2])
        torch.testing.assert_close(direct, helper)

    def test_sequences_cover_frames_once_and_exclude_finalization(self):
        episodes = examples()
        dataset = r.Sequences(episodes, 'train', 8)
        seen = 0
        for i, e in enumerate(dataset.episodes):
            e['structured_targets'][e['policy_length']:] = 9999
        for first in range(0, len(dataset), 2):
            x, y, mask = dataset.batch(range(first, min(first+2, len(dataset))), 'cpu')
            self.assertFalse((y[mask] == 9999).any())
            seen += int(mask.sum())
        self.assertEqual(seen, 42)
        x, y, mask = dataset.batch([0], 'cpu')
        torch.testing.assert_close(x[:, 0], x[:, 1])
        torch.testing.assert_close(x[:, 1], x[:, 2])
        np.testing.assert_array_equal(x[0, 2].numpy(), episodes[0]['latents'][0])

    def test_stats_do_not_use_validation_or_finalization(self):
        e = examples()
        before = r.fit_statistics(e)
        e[2]['latents'][:] = 999
        e[3]['structured_targets'][:] = 999
        for a in e[:2]:
            a['latents'][a['policy_length']:] = 999
            a['structured_targets'][a['policy_length']:] = 999
        self.assertEqual(before, r.fit_statistics(e))
        for group in r.BINARY_GROUPS:
            self.assertEqual(len(set(np.array(before['positive_weights'])[r.GROUPS[group]])), 1)

    def test_loss_masks_and_gradients(self):
        e = examples()
        stats = r.fit_statistics(e)
        model = r.PhysicalReadout(stats, 16)
        objective = r.Objective(stats['positive_weights'])
        x, y, mask = r.Sequences(e, 'train', 8).batch([2], 'cpu')
        p = model(x)
        loss = objective(p, y, mask)
        y2 = y.clone()
        y2[~mask] = 999
        self.assertAlmostEqual(float(loss), float(objective(p, y2, mask)), places=6)
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_bfloat16_outputs_keep_matching_and_gradients_float32(self):
        e = examples()
        stats = r.fit_statistics(e)
        model = r.PhysicalReadout(stats, 16)
        objective = r.Objective(stats['positive_weights'])
        x, y, mask = r.Sequences(e, 'train', 8).batch([0, 2], 'cpu')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            pred = model(x)
        self.assertEqual(pred.dtype, torch.float32)
        loss = objective(pred, y, mask)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_positive_weight_logit_correction(self):
        stats = r.fit_statistics(examples())
        stats['positive_weights'] = [4.]*59
        model = r.PhysicalReadout(stats, 16)
        output = torch.zeros(1, 1, 59)
        # Weighted BCE optimum at p=0.2, w=4: odds=4*p/(1-p)=1.
        corrected = model.calibrated_logits(output)
        torch.testing.assert_close(corrected[..., r.BINARY].sigmoid(),
                                   torch.full((1, 1, 24), .2))
        torch.testing.assert_close(corrected[..., r.CONT], output[..., r.CONT])

    def test_cache_hash_split_and_mask_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = cache_fixture(root)
            episodes, proof = r.load_cache(root, expected_episodes=4)
            self.assertEqual(len(episodes), 3)  # test split never loaded by default
            self.assertEqual(proof['split_episodes'], {'train': 2, 'val': 1, 'test': 1})
            first = root/manifest['episodes'][0]['cache_file']
            with first.open('ab') as f:
                f.write(b'tamper')
            with self.assertRaisesRegex(ValueError, 'Corrupt cache'):
                r.load_cache(root, expected_episodes=4)

    def test_archive_packaging_preserves_existing_and_checks_sources(self):
        project = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location('pack_test', project/'analysis/prepare_colab_readout.py')
        packer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(packer)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source'
            source.mkdir()
            manifest = cache_fixture(source)
            archive = root/'upload.zip'
            report = packer.package(source, archive, expected_episodes=4)
            self.assertEqual(report['sha256'], r.sha256(archive))
            with self.assertRaises(FileExistsError):
                packer.package(source, archive, expected_episodes=4)
            with (source/manifest['episodes'][0]['cache_file']).open('ab') as f:
                f.write(b'tamper')
            with self.assertRaisesRegex(ValueError, 'Invalid cache file'):
                packer.package(source, root/'other.zip', expected_episodes=4)

    def test_metrics_known_units_and_sparse_undefined(self):
        m = r.Metrics()
        p, y = torch.zeros(1, 1, 59), torch.zeros(1, 1, 59)
        p[..., r.GROUPS['hand']] = 1  # 0.1m -> 100mm
        p[..., r.BINARY] = -100
        m.update(p, y, torch.ones(1, 1, dtype=torch.bool))
        report = m.report()
        self.assertEqual(report['continuous']['hand']['mae'], 100)
        self.assertIsNone(report['binary']['box_support']['recall'])
        self.assertIsNone(report['binary']['box_support']['precision'])
        self.assertEqual(report['binary']['box_support']['tn'], 12)

    def test_short_training_decreases_loss(self):
        e = examples()
        stats = r.fit_statistics(e)
        r.seed_all(4)
        model = r.PhysicalReadout(stats, 32)
        o = r.Objective(stats['positive_weights'])
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        x, y, mask = r.Sequences(e, 'train', 8).batch([0, 1], 'cpu')
        first = float(o(model(x), y, mask))
        for _ in range(25):
            opt.zero_grad()
            loss = o(model(x), y, mask)
            loss.backward()
            opt.step()
        self.assertLess(float(o(model(x), y, mask)), first*.8)

    def test_epoch_resume_restores_optimizer_rng_and_best_export(self):
        episodes = examples()
        config = r.Config(hidden=16, batch=2, sequence=8, epochs=3, patience=5, bf16=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, summary_a = r.train(episodes, {'test': True}, root/'a', config, 'cpu')
            original = r.atomic_save
            def interrupted(path, value):
                original(path, value)
                if Path(path).name == 'latest.pt' and value['epoch'] == 1:
                    raise RuntimeError('simulated disconnect after atomic epoch commit')
            with patch.object(r, 'atomic_save', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'simulated disconnect'):
                    r.train(episodes, {'test': True}, root/'b', config, 'cpu')
            # best.pt was not yet exported, but latest has the best weights.
            self.assertFalse((root/'b/best.pt').exists())
            b, summary_b = r.train(episodes, {'test': True}, root/'b', config, 'cpu')
            for k, v in a.state_dict().items():
                torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
            self.assertEqual(summary_a['best_epoch'], summary_b['best_epoch'])
            exported, _ = r.load_readout(root/'b/best.pt')
            for k, v in b.state_dict().items():
                torch.testing.assert_close(v, exported.state_dict()[k])
            wrong = copy.copy(config)
            wrong.seed += 1
            with self.assertRaisesRegex(ValueError, 'Resume rejected'):
                r.train(episodes, {'test': True}, root/'b', wrong, 'cpu')

    def test_restart_after_disconnect_before_first_epoch(self):
        config = r.Config(hidden=16, batch=2, epochs=1, bf16=False)
        with tempfile.TemporaryDirectory() as temp:
            original = r.atomic_json
            def interrupted(path, value):
                original(path, value)
                if Path(path).name == 'constant-baseline.json':
                    raise RuntimeError('simulated setup disconnect')
            with patch.object(r, 'atomic_json', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'setup disconnect'):
                    r.train(examples(), {}, temp, config, 'cpu')
            _, summary = r.train(examples(), {}, temp, config, 'cpu')
            self.assertEqual(summary['completed_epochs'], 1)

    def test_imagined_diagnostic_uses_only_start_and_action_history(self):
        class FakeWorld(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('fixed', torch.zeros(1))
                self.actions_seen = None
            def action_encoder(self, a):
                self.actions_seen = a.clone()
                return a
            def rollout(self, z, a, steps):
                self.start = z.clone()
                return z[:, -1:].expand(-1, steps, -1)
        e = examples()
        model = r.PhysicalReadout(r.fit_statistics(e), 16)
        wm = FakeWorld()
        with tempfile.TemporaryDirectory() as temp:
            a = r.imagined_diagnostic(model, wm, e, Path(temp)/'a.json', windows_per_scene=1)
            original = copy.deepcopy(e)
            # First diagnostic window starts at zero. True future changes must
            # affect the real-latent result but not the imagined-latent inputs.
            e[2]['latents'][3:] += 50
            b = r.imagined_diagnostic(model, wm, e, Path(temp)/'b.json', windows_per_scene=1)
            self.assertEqual(a['metrics']['imagined_latents'], b['metrics']['imagined_latents'])
            self.assertNotEqual(a['metrics']['real_latents'], b['metrics']['real_latents'])
            np.testing.assert_array_equal(wm.start[0].numpy(), original[2]['latents'][:3])
            np.testing.assert_array_equal(wm.actions_seen[0].numpy(), original[2]['actions_normalized'][:18])
            self.assertTrue(a['world_model_unchanged'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

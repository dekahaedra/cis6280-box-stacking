"""Read-only, source-backed audit of a completed aligned shard cache.

Large files stay on the external drive. Only the requested small JSON report
is written. This does not train a model or re-encode the full image corpus.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from build_shard_cache import DEFAULT_OUT, DATA_ROOT, packed_episodes
from build_aligned_sample import sha256_file
from physical_features import BINARY_INDICES, SCHEMA_PATH
from validate_feature_schema import vector_at


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--report',type=Path,default=DATA_ROOT/'audits/data-inspection/first-shard-cache-verification.json')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--selection-plan',type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.cache/'manifest.json').read_text())
    config=json.loads((args.cache/'config.json').read_text())
    if manifest['status']!='verified_complete':
        raise ValueError('Cache is not sealed as complete')
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    assert config_hash==manifest['config_sha256']
    assert config['schema_sha256']==sha256_file(SCHEMA_PATH)
    assert config['encoder']['checkpoint_sha256']==sha256_file(Path(manifest['checkpoint']))
    expected_episodes=2 if args.smoke else 500
    assert len(manifest['episodes'])==expected_episodes
    records={r['episode_id']:r for r in manifest['episodes']}
    assert len(records)==expected_episodes
    selected = None
    if args.selection_plan is not None:
        plan = json.loads(args.selection_plan.read_text())
        entries = [s for s in plan['shards'] if Path(s['source_relative']).name == Path(manifest['source_shard']).name]
        assert len(entries) == 1 and plan['format'] == 'cis6280-readout-five-shards-v1'
        selected = entries[0]
        assert {(r['episode_id'], r['scene_seed'], r['split']) for r in records.values()} == {
            (r['episode_id'], r['scene_seed'], r['split']) for r in selected['episodes']}
        assert config['source_archive_sha256'] == selected['source_sha256']
    assert {p.name for p in (args.cache/'episodes').glob('*.npz')}=={Path(r['cache_file']).name for r in records.values()}
    mean=np.asarray(config['action_mean'],np.float32)
    std=np.asarray(config['action_std'],np.float32)
    count=policy_count=transitions=agent_steps=windows=0
    train_count=0
    latent_sum=np.zeros(192,np.float64)
    target_sum=np.zeros(59,np.float64)
    splits=Counter()
    seen=set()
    source_cases={}
    for eid,files in packed_episodes(Path(manifest['source_shard']),set(records)):
        r=records[eid]
        source_meta=json.loads(files['metadata.json'])
        source_record=json.loads(files['record.json'])
        assert r['split']==source_meta['split']==source_record['split']
        assert r['scene_seed']==source_meta['scene_seed']
        assert r['scene_seed'] not in seen
        seen.add(r['scene_seed'])
        for key in ('metadata','observations','privileged'):
            name=Path(source_record[key]).name
            digest=hashlib.sha256(files[name]).hexdigest()
            assert digest==source_record['sha256'][key]==r['source_file_sha256'][name]
        path=args.cache/r['cache_file']
        assert sha256_file(path)==r['cache_sha256']
        with np.load(path,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        assert 'rgb_tiled' not in arrays and 'rgb' not in arrays
        for key,description in r['arrays'].items():
            assert list(arrays[key].shape)==description['shape']
            assert str(arrays[key].dtype)==description['dtype']
            assert np.isfinite(arrays[key]).all()
        with np.load(io.BytesIO(files['observations.npz']),allow_pickle=False) as z:
            raw={key:z[key] for key in ('rgb_steps','actions','agent_action_mask','timestamps')}
        with np.load(io.BytesIO(files['privileged.npz']),allow_pickle=False) as z:
            flat={key:z[key].reshape(-1) for key in ('hand_point','object_bounds','object_velocity',
                'object_table_support','object_hand_contacts','object_ground_contacts','object_support')}
        steps=raw['rgb_steps']
        n=len(steps)
        assert arrays['latents'].shape==(n,192) and arrays['latents'].dtype==np.float32
        assert arrays['structured_targets'].shape==(n,59) and arrays['structured_targets'].dtype==np.float32
        np.testing.assert_array_equal(arrays['raw_observation_step'],steps)
        np.testing.assert_array_equal(arrays['source_rgb_index'],np.arange(n))
        np.testing.assert_array_equal(arrays['timestamps'],raw['timestamps'][steps])
        control=source_meta['control_steps']
        np.testing.assert_array_equal(arrays['observation_policy_domain'],steps<=control)
        actual_steps=arrays['raw_action_step'][arrays['action_valid_mask']]
        np.testing.assert_array_equal(actual_steps,np.arange(len(raw['actions'])))
        np.testing.assert_array_equal(arrays['actions_raw'][arrays['action_valid_mask']],raw['actions'])
        np.testing.assert_array_equal(arrays['agent_action_mask'][arrays['action_valid_mask']],raw['agent_action_mask'])
        assert not arrays['agent_action_mask'][~arrays['action_valid_mask']].any()
        assert (arrays['actions_raw'][~arrays['action_valid_mask']]==0).all()
        assert (arrays['raw_action_step'][~arrays['action_valid_mask']]==-1).all()
        expected_normalized=np.where(arrays['action_valid_mask'][...,None],(arrays['actions_raw']-mean)/std,0).reshape(n,125)
        np.testing.assert_array_equal(arrays['actions_normalized'],expected_normalized)
        next_row=arrays['next_row_index']
        np.testing.assert_array_equal(next_row,np.r_[np.arange(1,n),-1])
        np.testing.assert_array_equal(steps[:-1]+arrays['action_valid_mask'][:-1].sum(1),steps[1:])
        expected_full=(next_row>=0)&arrays['action_valid_mask'].all(1)
        expected_policy=expected_full&arrays['agent_action_mask'].all(1)
        np.testing.assert_array_equal(arrays['transition_mask'],expected_full)
        np.testing.assert_array_equal(arrays['policy_transition_mask'],expected_policy)
        starts=np.asarray([i for i in range(n-18) if expected_policy[i:i+18].all()],np.int32)
        np.testing.assert_array_equal(arrays['policy_window_start'],starts)
        assert len(starts)==max(0,control//5-17)
        origin=[source_meta['scene']['goal_x'],source_meta['scene']['goal_y'],0.]
        oracle=np.asarray([vector_at(flat,int(t),origin) for t in steps],np.float32)
        np.testing.assert_allclose(arrays['structured_targets'],oracle,rtol=1e-6,atol=2e-6)
        assert np.isin(arrays['structured_targets'][:,BINARY_INDICES],(0,1)).all()
        for i in range(4):
            assert (arrays['structured_targets'][:,3+11*i+3:3+11*i+8]>=0).all()
        assert r['verification']['every_saved_array_reloaded']
        assert r['verification']['source_checksums']
        assert r['verification']['encoder_audit_frames']==3
        count+=n
        policy_count+=int(arrays['observation_policy_domain'].sum())
        transitions+=int(expected_policy.sum())
        agent_steps+=int(arrays['agent_action_mask'].sum())
        windows+=len(starts)
        splits[r['split']]+=1
        if r['split']=='train':
            mask=arrays['observation_policy_domain']
            train_count+=int(mask.sum())
            latent_sum+=arrays['latents'][mask].astype(np.float64).sum(0)
            target_sum+=arrays['structured_targets'][mask].astype(np.float64).sum(0)
        source_cases[eid]=(r,steps)
        if len(seen)%50==0:
            print(f'Source-backed verification: {len(seen)}/{expected_episodes} episodes',flush=True)
        if len(seen)==expected_episodes:
            break
    assert len(seen)==expected_episodes
    assert count==manifest['observations'] and policy_count==manifest['policy_observations']
    assert transitions==manifest['policy_transitions'] and windows==manifest['policy_windows_context3_future16']
    statistics=json.loads((args.cache/'train-statistics.json').read_text())
    assert train_count==statistics['training_policy_observations']==manifest['train_statistics_policy_observations']
    np.testing.assert_allclose(latent_sum/train_count,statistics['latent_mean'],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(target_sum/train_count,statistics['structured_mean'],rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(target_sum[BINARY_INDICES].astype(np.int64),statistics['binary_positive_counts'])
    # Cross-check every overlapping image of the previously verified small sample.
    overlaps=0
    with np.load(DATA_ROOT/'audits/aligned-sample-v1/aligned-sample.npz',allow_pickle=False) as sample:
        sample_manifest=json.loads((DATA_ROOT/'audits/aligned-sample-v1/manifest.json').read_text())
        for episode_index,e in enumerate(sample_manifest['episodes']):
            if e['episode_id'] not in records:
                continue
            r,steps=source_cases[e['episode_id']]
            indices=np.flatnonzero(sample['episode_index']==episode_index)
            lookup={int(t):i for i,t in enumerate(steps)}
            cache_rows=[lookup[int(t)] for t in sample['raw_observation_step'][indices]]
            with np.load(args.cache/r['cache_file'],allow_pickle=False) as z:
                np.testing.assert_allclose(z['latents'][cache_rows],sample['latents'][indices],rtol=3e-4,atol=1e-4)
                np.testing.assert_array_equal(z['structured_targets'][cache_rows],sample['structured_targets'][indices])
                np.testing.assert_array_equal(z['actions_raw'][cache_rows],sample['actions_raw'][indices])
                np.testing.assert_array_equal(z['agent_action_mask'][cache_rows],sample['agent_action_mask'][indices])
            overlaps+=len(indices)
    assert overlaps == (61 if selected is None or selected['id'] == 0 else 0)
    if selected is not None:
        assert dict(splits) == selected['splits']
    if not args.smoke and (selected is None or selected['id'] == 0):
        assert dict(splits)=={'train':394,'test':53,'val':53}
        assert (count,policy_count,transitions,agent_steps,windows)==(184487,173277,172777,864115,164277)
    report=dict(passed=True,cache=str(args.cache.resolve()),episodes=expected_episodes,
        observations=count,policy_observations=policy_count,policy_transitions=transitions,
        policy_action_steps=agent_steps,policy_windows_context3_future16=windows,
        splits=dict(splits),train_statistics_policy_observations=train_count,
        verified_small_sample_overlaps=overlaps,cache_array_bytes=manifest['cache_array_bytes'],
        scope='All cached episodes checked against original source labels/actions/masks/indexing and cache hashes. Producer re-encoded three image witnesses per episode; this audit does not independently re-encode every image.',
        no_rgb_copies=True,all_large_cache_files_external=not args.smoke)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

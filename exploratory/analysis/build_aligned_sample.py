"""Prepare, encode, and independently verify a small real-data training sample.

Requires NumPy; encode/verify additionally require PyTorch and the real course
checkpoint. Source archives and checkpoints are read-only. No model is trained.
"""
import argparse
import os
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from physical_features import (BINARY_INDICES, CONTINUOUS_INDICES, REQUIRED_FIELDS,
                               SCHEMA, SCHEMA_PATH, structured_targets)

DEFAULT_SHARD = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'bc-noise-4cube-20k/episodes-00000-of-00040.tar'
DEFAULT_OUT = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'audits/aligned-sample-v1'
PREFIX = 'bc-F2-c10-iid-100k-step-050000-s'
SUFFIX = '-iid-0p005-0p2_log_z0p1-r0'
EPISODES = [f'{PREFIX}{seed}{SUFFIX}' for seed in (400000,400004)]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_episodes(shard, episode_ids):
    wanted = set(episode_ids)
    contents = {eid:{} for eid in episode_ids}
    names = ('metadata.json','record.json','observations.npz','privileged.npz')
    with tarfile.open(shard, 'r:') as archive:
        for member in archive:
            parts = member.name.split('/')
            if not member.isfile() or len(parts)<3 or parts[-2] not in wanted or parts[-1] not in names:
                continue
            if parts[-1] in contents[parts[-2]]:
                raise ValueError('Duplicate episode archive member')
            contents[parts[-2]][parts[-1]] = archive.extractfile(member).read()
            if all(len(v)==len(names) for v in contents.values()):
                break
    episodes = []
    for eid in episode_ids:
        files = contents[eid]
        if set(files) != set(names):
            raise ValueError(f'Missing source files for {eid}')
        meta,record = (json.loads(files[n]) for n in ('metadata.json','record.json'))
        if meta['episode_id']!=eid or meta['split']!='train' or meta['execution_status']!='ok':
            raise ValueError('Sample must use valid training episodes')
        if meta['camera_names']!=['front','side']:
            raise ValueError('Unexpected camera ordering')
        hashes = {}
        for key in ('metadata','observations','privileged'):
            name = Path(record[key]).name
            digest = hashlib.sha256(files[name]).hexdigest()
            if digest!=record['sha256'][key]:
                raise ValueError(f'Source checksum mismatch: {eid}/{name}')
            hashes[name] = digest
        with np.load(io.BytesIO(files['observations.npz']), allow_pickle=False) as archive:
            obs = {k:archive[k] for k in ('rgb','rgb_steps','actions','agent_action_mask','timestamps')}
        with np.load(io.BytesIO(files['privileged.npz']), allow_pickle=False) as archive:
            privileged = {k:archive[k] for k in REQUIRED_FIELDS}
        total = len(obs['actions'])
        if obs['actions'].shape!=(total,25) or len(obs['timestamps'])!=total+1:
            raise ValueError('State/action alignment mismatch')
        if not np.array_equal(obs['agent_action_mask'], np.arange(total)<meta['control_steps']):
            raise ValueError('Unexpected policy/finalization mask')
        if len(obs['rgb_steps'])!=len(obs['rgb']) or np.any(np.diff(obs['rgb_steps'])<=0):
            raise ValueError('Invalid image indexing')
        if obs['rgb'].shape[1:]!=(2,128,128,3) or obs['rgb'].dtype!=np.uint8:
            raise ValueError('Unexpected RGB camera format')
        if not np.allclose(np.diff(obs['timestamps']), .1, rtol=0, atol=1e-7):
            raise ValueError('Unexpected control timing')
        episodes.append((meta,obs,privileged,hashes))
    return episodes


def selected_steps(meta, obs):
    """A full early context+16-block window, control boundary, irregular tail."""
    control,total = meta['control_steps'],len(obs['actions'])
    boundary_start = (control//5-10)*5
    selected = set(range(boundary_start, boundary_start+19*5, 5))
    if meta['outcome_class']=='full_stack':
        selected.update(range(0,19*5,5))
    selected.update((total//5*5,total))
    available = set(obs['rgb_steps'].tolist())
    if not selected <= available:
        raise ValueError(f'Requested images missing: {sorted(selected-available)}')
    return np.asarray(sorted(selected),dtype=np.int32)


def build_source(episodes):
    parts,episode_info = [],[]
    for episode_index,(meta,obs,privileged,hashes) in enumerate(episodes):
        steps = selected_steps(meta,obs)
        lookup = {int(t):i for i,t in enumerate(obs['rgb_steps'])}
        rgb_index = np.asarray([lookup[int(t)] for t in steps],dtype=np.int32)
        frames = obs['rgb'][rgb_index]
        tiled = np.concatenate((frames[:,0],frames[:,1]),axis=2)
        count = len(steps)
        actions = np.zeros((count,5,25),dtype=np.float32)
        action_step = np.full((count,5),-1,dtype=np.int32)
        valid = np.zeros((count,5),dtype=bool)
        agent = np.zeros((count,5),dtype=bool)
        for i,t in enumerate(steps):
            length = min(5,len(obs['actions'])-int(t))
            if length:
                actions[i,:length] = obs['actions'][t:t+length]
                action_step[i,:length] = np.arange(t,t+length)
                valid[i,:length] = True
                agent[i,:length] = obs['agent_action_mask'][t:t+length]
        parts.append(dict(rgb_tiled=tiled,structured_targets=structured_targets(privileged,steps,meta),
            episode_index=np.full(count,episode_index,dtype=np.int16),raw_observation_step=steps,
            source_rgb_index=rgb_index,timestamps=obs['timestamps'][steps],
            observation_policy_domain=steps<=meta['control_steps'],actions_raw=actions,
            raw_action_step=action_step,action_valid_mask=valid,agent_action_mask=agent))
        episode_info.append(dict(episode_id=meta['episode_id'],scene_seed=meta['scene_seed'],
            split=meta['split'],outcome_class=meta['outcome_class'],control_steps=meta['control_steps'],
            total_transitions=len(obs['actions']),selected_observation_steps=steps.tolist(),
            source_file_sha256=hashes,camera_names=meta['camera_names'],action_dt=meta['action_dt']))
    result = {k:np.concatenate([p[k] for p in parts],axis=0) for k in parts[0]}
    lookup = {(int(e),int(t)):i for i,(e,t) in enumerate(zip(result['episode_index'],result['raw_observation_step']))}
    next_row = np.full(len(lookup),-1,dtype=np.int32)
    for i,(episode,t) in enumerate(zip(result['episode_index'],result['raw_observation_step'])):
        length = int(result['action_valid_mask'][i].sum())
        if length:
            next_row[i] = lookup.get((int(episode),int(t)+length),-1)
    result['next_row_index'] = next_row
    result['transition_mask'] = (next_row>=0)&result['action_valid_mask'].all(axis=1)
    result['policy_transition_mask'] = result['transition_mask']&result['agent_action_mask'].all(axis=1)
    windows = []
    for episode,t in lookup:
        keys = [(episode,t+5*k) for k in range(-2,17)]
        if all(k in lookup for k in keys):
            indices = [lookup[k] for k in keys]
            if result['policy_transition_mask'][indices[2:-1]].all():
                windows.append(indices)
    result['policy_windows_context3_future16'] = np.asarray(windows,dtype=np.int32).reshape(-1,19)
    if not len(windows):
        raise ValueError('Sample lacks a complete all-policy context3+future16 window')
    if not np.isfinite(result['actions_raw']).all() or np.max(np.abs(result['actions_raw']))>1.000001:
        raise ValueError('Invalid raw actions')
    return result,episode_info


def array_summary(arrays):
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()}


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    arrays,episodes = build_source(read_episodes(args.shard,EPISODES))
    path = args.out/'source-sample.npz'
    np.savez_compressed(path,**arrays)
    manifest = dict(sample_id='aligned-sample-v1',status='source_aligned_encoder_pending',
        schema_id=SCHEMA['schema_id'],schema_sha256=sha256_file(SCHEMA_PATH),
        source_shard=str(args.shard.resolve()),source_archive_size_bytes=args.shard.stat().st_size,
        episodes=episodes,arrays=array_summary(arrays),source_sample_sha256=sha256_file(path),
        encoder=None,checkpoint_required='jepa/smwm-c3/model.pt from YongYong/cis6280-stack-world-models-v2',
        conventions=dict(camera_tiling='front|side horizontally',raw_actions='unnormalized executed target increments',
            padding='Invalid actions are zeros with raw_action_step=-1; never treat padding as a demonstration.',
            observations='A raw step equal to control_steps remains in the policy observation domain.',
            transitions='Use next_row_index plus transition_mask; never infer adjacency across sampling gaps.',
            policy_training='Use policy_transition_mask; crossing-finalization and incomplete blocks are false.',
            image_storage='RGB duplicated only in this small audit sample; a full cache can retain source references instead.',
            structured_targets='Ground-truth supervision only, not policy inputs; no fitted dataset statistics.'),
        metadata=dict(context=3,future_blocks=16,stride=5,latent_dim=192,structured_dim=59))
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status=manifest['status'],observations=len(arrays['rgb_tiled']),
        valid_policy_transitions=int(arrays['policy_transition_mask'].sum()),
        policy_windows=len(arrays['policy_windows_context3_future16']),bytes=path.stat().st_size),indent=2))


def import_model():
    sys.path.insert(0,str(ROOT/'cis6280-final-project-main'))
    import torch
    from assignment.training.training.jepa import load_model
    return torch,load_model


def encoder_digest(model):
    digest = hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith(('encoder.','projector.','pixel_mean','pixel_std')):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_provenance(path):
    """Record checkpoint hash and HF download revision/hash if available."""
    digest = sha256_file(path)
    provenance = dict(checkpoint_sha256=digest,
        source_repository='YongYong/cis6280-stack-world-models-v2',
        source_filename='jepa/smwm-c3/model.pt')
    for root in path.resolve().parents:
        candidate = root/'.cache/huggingface/download/jepa/smwm-c3/model.pt.metadata'
        if candidate.is_file():
            lines = candidate.read_text().splitlines()
            if len(lines)>=2:
                revision,etag = lines[:2]
                if len(etag)==64 and etag!=digest:
                    raise ValueError('Checkpoint does not match its Hugging Face download hash')
                provenance.update(source_revision=revision,download_etag=etag,
                    download_hash_verified=len(etag)==64 and etag==digest)
            break
    return provenance


def model_and_statistics(path,threads):
    if not path.is_file():
        raise FileNotFoundError(f'Released course checkpoint is required: {path}')
    torch,load_model = import_model()
    torch.set_num_threads(threads)
    model,info = load_model(path,'cpu')
    if model.cfg.dim!=192 or tuple(model.cfg.image)!=(128,256) or model.cfg.proprio_dim!=0:
        raise ValueError('Checkpoint does not match the frozen RGB-only course interface')
    model.eval().requires_grad_(False)
    mean,std = np.asarray(info['action_mean'],np.float32),np.asarray(info['action_std'],np.float32)
    if mean.shape!=(25,) or std.shape!=(25,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError('Expected checkpoint-provided 25-D action statistics')
    return torch,model,mean,std


def encode(args):
    torch,model,mean,std = model_and_statistics(args.model,args.threads)
    manifest = json.loads((args.out/'manifest.json').read_text())
    source = args.out/'source-sample.npz'
    if sha256_file(source)!=manifest['source_sample_sha256'] or sha256_file(SCHEMA_PATH)!=manifest['schema_sha256']:
        raise ValueError('Source sample or schema changed; prepare again')
    with np.load(source,allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    before = encoder_digest(model)
    vectors = []
    with torch.inference_mode():
        for start in range(0,len(arrays['rgb_tiled']),args.batch):
            x = torch.from_numpy(np.ascontiguousarray(arrays['rgb_tiled'][start:start+args.batch]))[:,None]
            vectors.append(model.encode(x)[:,0].float().cpu().numpy())
            print(f'Encoded {min(start+args.batch,len(arrays["rgb_tiled"]))}/{len(arrays["rgb_tiled"])} frames',flush=True)
    arrays['latents'] = np.concatenate(vectors).astype(np.float32)
    if not np.isfinite(arrays['latents']).all() or arrays['latents'].shape!=(len(arrays['rgb_tiled']),192):
        raise ValueError('Invalid encoder output')
    arrays['actions_normalized'] = np.where(arrays['action_valid_mask'][...,None],
        (arrays['actions_raw']-mean)/std,0).reshape(-1,125).astype(np.float32)
    after = encoder_digest(model)
    if before!=after or any(p.requires_grad for p in model.parameters()) or model.training:
        raise ValueError('Encoder/projector was not preserved frozen')
    path = args.out/'aligned-sample.npz'
    np.savez_compressed(path,**arrays)
    manifest.update(status='encoded_pending_independent_verification',arrays=array_summary(arrays),
        aligned_sample_sha256=sha256_file(path),
        encoder=dict(path=str(args.model.resolve()),**checkpoint_provenance(args.model),
            state_sha256_before=before,state_sha256_after=after,eval_mode=True,parameters_frozen=True,
            device='cpu',dtype='float32',batch=args.batch,torch_version=torch.__version__,
            numpy_version=np.__version__,python_version=platform.python_version(),
            latent_normalization='Unnormalized model.encode output; do not fit policy statistics on this sample.',
            action_normalization='Checkpoint training statistics; no statistics fitted on the sample.',
            action_mean=mean.tolist(),action_std=std.tolist()))
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Saved',path,'bytes',path.stat().st_size)


def verify(args):
    manifest = json.loads((args.out/'manifest.json').read_text())
    path = args.out/'aligned-sample.npz'
    if sha256_file(path)!=manifest['aligned_sample_sha256']:
        raise ValueError('Aligned sample checksum mismatch')
    if sha256_file(args.model)!=manifest['encoder']['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from sample provenance')
    if sha256_file(SCHEMA_PATH)!=manifest['schema_sha256']:
        raise ValueError('Feature schema differs from sample provenance')
    with np.load(path,allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    source_episodes = read_episodes(Path(manifest['source_shard']),[e['episode_id'] for e in manifest['episodes']])
    expected,_ = build_source(source_episodes)
    for key,values in expected.items():
        np.testing.assert_array_equal(arrays[key],values,err_msg=key)
    # Independent scalar extraction from the schema-selection audit, not the
    # vectorized implementation used by the builder.
    from validate_feature_schema import decoded_state, vector_at
    sys.path.insert(0,str(ROOT/'cis6280-final-project-main'))
    from assignment.training.data.signals import tower
    max_height_error = 0.
    for episode,(meta,obs,privileged,hashes) in enumerate(source_episodes):
        flat = {k:v.reshape(-1) for k,v in privileged.items()}
        origin = [meta['scene']['goal_x'],meta['scene']['goal_y'],0.]
        indices = np.flatnonzero(arrays['episode_index']==episode)
        oracle = np.asarray([vector_at(flat,int(arrays['raw_observation_step'][i]),origin) for i in indices],np.float32)
        np.testing.assert_allclose(arrays['structured_targets'][indices],oracle,rtol=1e-6,atol=2e-6)
        for i in indices:
            t = int(arrays['raw_observation_step'][i])
            j = int(arrays['source_rgb_index'][i])
            assert int(obs['rgb_steps'][j])==t
            assert arrays['timestamps'][i]==obs['timestamps'][t]
            assert arrays['observation_policy_domain'][i]==(t<=meta['control_steps'])
            np.testing.assert_array_equal(arrays['rgb_tiled'][i,:,:128],obs['rgb'][j,0])
            np.testing.assert_array_equal(arrays['rgb_tiled'][i,:,128:],obs['rgb'][j,1])
            length = int(arrays['action_valid_mask'][i].sum())
            assert length==min(5,len(obs['actions'])-t)
            np.testing.assert_array_equal(arrays['raw_action_step'][i,:length],np.arange(t,t+length))
            np.testing.assert_array_equal(arrays['agent_action_mask'][i,:length],obs['agent_action_mask'][t:t+length])
            assert not arrays['action_valid_mask'][i,length:].any()
            assert not arrays['agent_action_mask'][i,length:].any()
            assert np.all(arrays['raw_action_step'][i,length:]==-1)
            assert np.all(arrays['actions_raw'][i,length:]==0)
            np.testing.assert_array_equal(arrays['actions_raw'][i,:length],obs['actions'][t:t+length])
            next_index = int(arrays['next_row_index'][i])
            if next_index>=0:
                assert arrays['episode_index'][next_index]==episode
                assert arrays['raw_observation_step'][next_index]==t+length
                assert length>0
            # Compare against the actual course implementation, rather than
            # only the independent standard-library transcription.
            truth_row = {k:v[t] for k,v in privileged.items() if k.startswith('object_')}
            members,height = tower(truth_row,origin[:2],meta['scene']['goal_half_width'])
            bounds,table,hand,ground,support = decoded_state(arrays['structured_targets'][i],origin)
            decoded_row = dict(object_bounds=np.asarray(bounds).reshape(4,2,3),
                object_table_support=np.asarray(table),object_hand_contacts=np.asarray(hand,dtype=np.int16),
                object_ground_contacts=np.asarray(ground,dtype=np.int16),object_support=np.asarray(support))
            actual_members,actual_height = tower(decoded_row,origin[:2],meta['scene']['goal_half_width'])
            np.testing.assert_array_equal(actual_members,members)
            max_height_error = max(max_height_error,abs(height-actual_height))
            assert abs(height-actual_height)<5e-8
    torch,model,mean,std = model_and_statistics(args.model,args.threads)
    recomputed = []
    # Different batch partition checks that eval-mode encoding does not depend
    # materially on other frames in a batch (including BatchNorm state).
    with torch.inference_mode():
        for start in range(0,len(arrays['rgb_tiled']),3):
            x = torch.from_numpy(np.ascontiguousarray(arrays['rgb_tiled'][start:start+3]))[:,None]
            recomputed.append(model.encode(x)[:,0].float().cpu().numpy())
    recomputed = np.concatenate(recomputed)
    np.testing.assert_allclose(arrays['latents'],recomputed,rtol=1e-4,atol=2e-5)
    expected_normalized = np.where(arrays['action_valid_mask'][...,None],(arrays['actions_raw']-mean)/std,0).reshape(-1,125)
    np.testing.assert_allclose(arrays['actions_normalized'],expected_normalized,rtol=0,atol=0)
    crossing = arrays['action_valid_mask'].all(1)&arrays['agent_action_mask'].any(1)&~arrays['agent_action_mask'].all(1)
    partial = arrays['action_valid_mask'].any(1)&~arrays['action_valid_mask'].all(1)
    if not crossing.any() or not partial.any():
        raise ValueError('Sample failed to cover boundary and partial-block cases')
    assert not arrays['policy_transition_mask'][crossing|partial].any()
    for window in arrays['policy_windows_context3_future16']:
        assert len(set(arrays['episode_index'][window]))==1
        np.testing.assert_array_equal(np.diff(arrays['raw_observation_step'][window]),np.full(18,5))
        assert arrays['policy_transition_mask'][window[2:-1]].all()
    window = arrays['policy_windows_context3_future16'][0]
    context = torch.from_numpy(arrays['latents'][window[:3]])[None]
    # Two past action blocks align the three context frames, followed by the
    # sixteen future blocks. This is exactly the existing rollout interface.
    actions = torch.from_numpy(arrays['actions_normalized'][window[:-1]])[None]
    with torch.inference_mode():
        smoke_rollout = model.rollout(context,model.action_encoder(actions),16)
    assert smoke_rollout.shape==(1,16,192) and torch.isfinite(smoke_rollout).all()
    if encoder_digest(model)!=manifest['encoder']['state_sha256_before']:
        raise ValueError('Encoder state not identical to original checkpoint')
    provenance = checkpoint_provenance(args.model)
    report = dict(passed=True,observations=len(arrays['latents']),latent_dimensions=192,
        structured_dimensions=59,valid_policy_transitions=int(arrays['policy_transition_mask'].sum()),
        policy_context3_future16_windows=len(arrays['policy_windows_context3_future16']),
        crossing_boundary_blocks=int(crossing.sum()),partial_tail_blocks=int(partial.sum()),
        encoder_recheck_max_abs_error=float(np.abs(arrays['latents']-recomputed).max()),
        task_readout_max_height_error_m=max_height_error,
        world_model_smoke_rollout_shape=list(smoke_rollout.shape),
        checkpoint_download_hash_verified=provenance.get('download_hash_verified'),
        verified=['source file checksums','source RGB camera tiling and observation indices',
            'source actions, timestamps, masks and padding','all 59 labels versus independent scalar extraction',
            'no false transitions across sample gaps or episode boundaries',
            'crossing/partial blocks excluded from policy transitions','context3+future16 window alignment',
            'real frozen course checkpoint and unchanged encoder/projector state',
            '192-D latents re-encoded with a different batch partition','original checkpoint action normalization',
            'actual course connected-tower readout','existing world-model context/action rollout interface'],
        scope='Two training episodes; a small alignment sample, not the full shard and not a trained head or evaluated planner.')
    (args.out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    manifest['status']='verified_complete'
    manifest['encoder'].update(provenance)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','encode','verify'))
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--shard',type=Path,default=DEFAULT_SHARD)
    parser.add_argument('--model',type=Path,default=Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'models/jepa/smwm-c3/model.pt')
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    if args.batch<1 or args.threads<1:
        parser.error('batch and threads must be positive')
    {'prepare':prepare,'encode':encode,'verify':verify}[args.stage](args)


if __name__=='__main__':
    main()

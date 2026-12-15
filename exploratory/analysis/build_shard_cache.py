"""Resumable frozen-encoder/physical-target cache for one raw episode TAR.

Large output is restricted to the external data directory. --smoke permits a
small two-episode local test. RGB is decoded in memory, never copied into the
cache. Each committed episode is source-checked, reloaded, and verified.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tarfile
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from physical_features import (BINARY_INDICES, CONTINUOUS_INDICES, REQUIRED_FIELDS,
                               SCHEMA, SCHEMA_PATH, structured_targets)
from build_aligned_sample import (DEFAULT_SHARD, EPISODES, checkpoint_provenance,
                                  encoder_digest, import_model, sha256_file)
from validate_feature_schema import vector_at

DATA_ROOT = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()
DEFAULT_OUT = DATA_ROOT/'processed/physical-readout-v1/shard-00000'
SOURCE_NAMES = {'metadata.json','observations.npz','privileged.npz','record.json'}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    temp = path.with_name('.'+path.name+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)


def emit(out,status,**values):
    row = dict(timestamp=utc_now(),pid=os.getpid(),status=status,**values)
    atomic_json(out/'progress.json',row)
    with (out/'run.log').open('a') as stream:
        stream.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)


def packed_episodes(shard,wanted=None):
    """Read one episode at a time, with compressed source bytes held in RAM."""
    current,files,seen = None,{},set()
    with tarfile.open(shard,'r:') as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts=member.name.split('/')
            if len(parts)!=3 or parts[0]!='episodes' or not parts[1] or parts[1] in ('.','..'):
                raise ValueError(f'Unexpected archive path: {member.name}')
            eid,name=parts[1:]
            if current is not None and eid!=current:
                if files:
                    if set(files)!=SOURCE_NAMES:
                        raise ValueError(f'Incomplete source episode: {current}')
                    yield current,files
                if eid in seen:
                    raise ValueError('Episode archive entries are not grouped uniquely')
                files={}
            if eid!=current:
                seen.add(eid)
                current=eid
            if wanted is not None and eid not in wanted:
                continue
            if name in SOURCE_NAMES:
                if name in files:
                    raise ValueError('Duplicate archive member')
                files[name]=archive.extractfile(member).read()
        if files:
            if set(files)!=SOURCE_NAMES:
                raise ValueError(f'Incomplete source episode: {current}')
            yield current,files


def checked_metadata(eid,files):
    meta,record=(json.loads(files[name]) for name in ('metadata.json','record.json'))
    if meta['episode_id']!=eid or meta['execution_status']!='ok':
        raise ValueError('Invalid source episode identity or execution status')
    for key in ('episode_id','scene_seed','split','control_steps','success','outcome_class'):
        if meta[key]!=record[key]:
            raise ValueError(f'Metadata/record mismatch: {key}')
    bucket=int(hashlib.sha256(f'stacking-split-v1/{int(meta["scene_seed"])}'.encode()).hexdigest(),16)%100
    split='train' if bucket<80 else 'val' if bucket<90 else 'test'
    if meta['split']!=split or meta['camera_names']!=['front','side'] or meta['rgb_every']!=5 or meta['action_dt']!=.1:
        raise ValueError('Unexpected scene split or observation/control interface')
    hashes={}
    for key in ('metadata','observations','privileged'):
        name=Path(record[key]).name
        digest=hashlib.sha256(files[name]).hexdigest()
        if digest!=record['sha256'][key] or len(files[name])!=record['bytes'][key]:
            raise ValueError(f'Source checksum/size mismatch: {eid}/{name}')
        hashes[name]=digest
    return meta,record,hashes


def arrays_from_source(files,meta,record,mean,std):
    with np.load(io.BytesIO(files['observations.npz']),allow_pickle=False) as z:
        obs={k:z[k] for k in ('rgb','rgb_steps','actions','agent_action_mask','timestamps')}
    with np.load(io.BytesIO(files['privileged.npz']),allow_pickle=False) as z:
        privileged={k:z[k] for k in REQUIRED_FIELDS}
    t=len(obs['actions'])
    control=meta['control_steps']
    if t!=record['transitions'] or obs['actions'].shape!=(t,25) or obs['agent_action_mask'].shape!=(t,):
        raise ValueError('Unexpected transition arrays')
    if obs['agent_action_mask'].dtype!=bool or not np.array_equal(obs['agent_action_mask'],np.arange(t)<control):
        raise ValueError('Policy/finalization mask inconsistent with metadata')
    if not np.isfinite(obs['actions']).all() or np.max(np.abs(obs['actions']))>1.000001:
        raise ValueError('Invalid recorded actions')
    if obs['timestamps'].shape!=(t+1,) or not np.isfinite(obs['timestamps']).all() or not np.allclose(np.diff(obs['timestamps']),.1,rtol=0,atol=1e-7):
        raise ValueError('Invalid numerical observation timing')
    steps=obs['rgb_steps'].astype(np.int32)
    expected=np.arange(0,t+1,5,dtype=np.int32)
    if expected[-1]!=t:
        expected=np.append(expected,t)
    if not np.array_equal(steps,expected):
        raise ValueError('Sparse RGB schedule missing, duplicated, or shifted')
    n=len(steps)
    if obs['rgb'].shape!=(n,2,128,128,3) or obs['rgb'].dtype!=np.uint8:
        raise ValueError('Unexpected RGB shape or dtype')
    targets=structured_targets(privileged,steps,meta)
    flat={key:value.reshape(-1) for key,value in privileged.items()}
    origin=[meta['scene']['goal_x'],meta['scene']['goal_y'],0.]
    oracle=np.asarray([vector_at(flat,int(step),origin) for step in steps],np.float32)
    np.testing.assert_allclose(targets,oracle,rtol=1e-6,atol=2e-6)
    tiled=np.concatenate((obs['rgb'][:,0],obs['rgb'][:,1]),axis=2)
    raw_steps=steps[:,None]+np.arange(5,dtype=np.int32)
    valid=raw_steps<t
    safe=np.minimum(raw_steps,t-1)
    actions=np.where(valid[...,None],obs['actions'][safe],0).astype(np.float32)
    agent=valid&obs['agent_action_mask'][safe]
    action_step=np.where(valid,raw_steps,-1).astype(np.int32)
    normalized=np.where(valid[...,None],(actions-mean)/std,0).reshape(n,125).astype(np.float32)
    next_row=np.arange(1,n+1,dtype=np.int32)
    next_row[-1]=-1
    if not np.array_equal(steps[:-1]+valid[:-1].sum(1),steps[1:]):
        raise ValueError('Action blocks do not connect adjacent image observations')
    full=(next_row>=0)&valid.all(1)
    policy=full&agent.all(1)
    starts=np.asarray([i for i in range(max(0,n-18)) if policy[i:i+18].all()],np.int32)
    arrays=dict(raw_observation_step=steps,source_rgb_index=np.arange(n,dtype=np.int32),
        timestamps=obs['timestamps'][steps],structured_targets=targets,
        observation_policy_domain=steps<=control,actions_raw=actions,actions_normalized=normalized,
        raw_action_step=action_step,action_valid_mask=valid,agent_action_mask=agent,
        next_row_index=next_row,transition_mask=full,policy_transition_mask=policy,
        policy_window_start=starts)
    if int(valid.sum())!=t or int(agent.sum())!=control or int(policy.sum())!=control//5:
        raise ValueError('Action conservation or policy-block count failed')
    if len(starts)!=max(0,control//5-17):
        raise ValueError('Context3/future16 window count mismatch')
    if int(arrays['observation_policy_domain'].sum())!=control//5+1:
        raise ValueError('Policy-domain image count mismatch')
    return arrays,tiled


def inference(torch,model,frames,batch,device):
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(frames),batch):
            x=torch.from_numpy(np.ascontiguousarray(frames[start:start+batch])).to(device)[:,None]
            chunks.append(model.encode(x)[:,0].float().cpu().numpy())
    z=np.concatenate(chunks).astype(np.float32)
    if z.shape!=(len(frames),192) or not np.isfinite(z).all():
        raise ValueError('Invalid latent output')
    return z


def save_episode(out,eid,arrays):
    path=out/'episodes'/f'{eid}.npz'
    temp=out/'.tmp'/f'{eid}.npz.partial'
    with temp.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(arrays):
            raise ValueError('Persisted array inventory mismatch')
        for key,value in arrays.items():
            np.testing.assert_array_equal(z[key],value,err_msg=key)
    return path,sha256_file(path)


def audit_indices(n):
    return np.unique(np.asarray((0,n//2,n-1),dtype=np.int32))


def verify_encoding(torch,model,tiled,latents,device):
    indices=audit_indices(len(tiled))
    reencoded=inference(torch,model,tiled[indices],1,device)
    np.testing.assert_allclose(latents[indices],reencoded,rtol=3e-4,atol=1e-4)
    return float(np.abs(latents[indices]-reencoded).max())


def episode_record(eid,meta,record,hashes,arrays,path,digest,config_hash,error):
    return dict(episode_id=eid,scene_seed=meta['scene_seed'],split=meta['split'],
        source_file_sha256=hashes,config_sha256=config_hash,
        cache_file='episodes/'+path.name,cache_sha256=digest,cache_bytes=path.stat().st_size,
        observations=len(arrays['latents']),transitions=record['transitions'],control_steps=meta['control_steps'],
        policy_observations=int(arrays['observation_policy_domain'].sum()),
        policy_transitions=int(arrays['policy_transition_mask'].sum()),
        policy_windows=len(arrays['policy_window_start']),
        crossing_blocks=int((arrays['action_valid_mask'].all(1)&arrays['agent_action_mask'].any(1)&~arrays['agent_action_mask'].all(1)).sum()),
        partial_blocks=int((arrays['action_valid_mask'].any(1)&~arrays['action_valid_mask'].all(1)).sum()),
        outcome_class=meta['outcome_class'],sampled_sigma=meta['noise']['sampled_sigma'],
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()},
        verification=dict(source_checksums=True,all_targets_independent_scalar_check=True,
            every_saved_array_reloaded=True,encoder_audit_frames=len(audit_indices(len(arrays['latents']))),
            encoder_recheck_max_abs_error=error),completed_at=utc_now())


def load_committed(out,eid,hashes,config_hash):
    record_path=out/'records'/f'{eid}.json'
    if not record_path.exists():
        return None
    r=json.loads(record_path.read_text())
    if r['config_sha256']!=config_hash or r['source_file_sha256']!=hashes or r['episode_id']!=eid:
        raise ValueError('Resume rejected: incompatible source or cache provenance')
    path=out/r['cache_file']
    if not path.is_file() or sha256_file(path)!=r['cache_sha256']:
        raise ValueError(f'Resume rejected: corrupt committed episode {eid}')
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    for key,description in r['arrays'].items():
        if list(arrays[key].shape)!=description['shape'] or str(arrays[key].dtype)!=description['dtype']:
            raise ValueError('Committed array shape/dtype mismatch')
    return r,arrays


def aggregate(records,out):
    stats_count=0
    z_sum,z_square=np.zeros(192,np.float64),np.zeros(192,np.float64)
    s_sum,s_square=np.zeros(59,np.float64),np.zeros(59,np.float64)
    for r in records:
        if r['split']!='train':
            continue
        with np.load(out/r['cache_file'],allow_pickle=False) as z:
            mask=z['observation_policy_domain']
            latent=z['latents'][mask].astype(np.float64)
            target=z['structured_targets'][mask].astype(np.float64)
        stats_count+=len(latent)
        z_sum+=latent.sum(0)
        z_square+=np.square(latent).sum(0)
        s_sum+=target.sum(0)
        s_square+=np.square(target).sum(0)
    if not stats_count:
        raise ValueError('No training policy-domain observations')
    stats=dict(training_policy_observations=stats_count,
        scope='Training split and policy-domain images only. Descriptive; not applied to caches or frozen policy.',
        latent_mean=(z_sum/stats_count).tolist(),
        latent_std=np.sqrt(np.maximum(0,z_square/stats_count-(z_sum/stats_count)**2)).tolist(),
        structured_continuous_indices=CONTINUOUS_INDICES.tolist(),
        structured_mean=(s_sum/stats_count).tolist(),
        structured_std=np.sqrt(np.maximum(0,s_square/stats_count-(s_sum/stats_count)**2)).tolist(),
        binary_indices=BINARY_INDICES.tolist(),binary_positive_counts=s_sum[BINARY_INDICES].astype(np.int64).tolist())
    atomic_json(out/'train-statistics.json',stats)
    return stats_count


def choose_device(args,torch,model):
    """Benchmark available Metal against CPU before committing any episode.

    A resumed cache retains its original device and numerical provenance.
    The existing tiny audit sample is used only as an in-memory timing input.
    """
    if args.device!='auto':
        return args.device
    config_path=args.out/'config.json'
    if config_path.is_file():
        return json.loads(config_path.read_text())['device']
    if not torch.backends.mps.is_available():
        atomic_json(args.out/'device-benchmark.json',dict(selected='cpu',mps_available=False))
        return 'cpu'
    sample=DATA_ROOT/'audits/aligned-sample-v1/aligned-sample.npz'
    if not sample.is_file():
        atomic_json(args.out/'device-benchmark.json',dict(selected='cpu',reason='No verified timing sample available'))
        return 'cpu'
    with np.load(sample,allow_pickle=False) as z:
        frames=z['rgb_tiled'][:16].copy()
    inference(torch,model,frames[:2],2,'cpu')
    start=time.perf_counter()
    reference=inference(torch,model,frames,args.batch,'cpu')
    cpu_seconds=time.perf_counter()-start
    result=dict(cpu_seconds=cpu_seconds,mps_available=True,frames=len(frames),batch=args.batch)
    try:
        model.to('mps')
        inference(torch,model,frames,args.batch,'mps')
        start=time.perf_counter()
        candidate=inference(torch,model,frames,args.batch,'mps')
        mps_seconds=time.perf_counter()-start
        np.testing.assert_allclose(candidate,reference,rtol=3e-4,atol=1e-4)
        result.update(mps_seconds=mps_seconds,max_abs_difference=float(np.abs(candidate-reference).max()),
                      selected='mps' if mps_seconds<cpu_seconds else 'cpu',numerical_check=True)
    except (RuntimeError,AssertionError) as error:
        result.update(selected='cpu',numerical_check=False,reason=str(error))
    model.to(result['selected'])
    atomic_json(args.out/'device-benchmark.json',result)
    emit(args.out,'running',stage='device_benchmark_complete',**result)
    return result['selected']


def run(args):
    if not args.shard.is_file():
        raise FileNotFoundError(args.shard)
    selected = None
    selection_path = getattr(args, 'selection_plan', None)
    if selection_path is not None:
        plan = json.loads(selection_path.read_text())
        if args.smoke or plan['format'] != 'cis6280-readout-five-shards-v1':
            raise ValueError('Selection plan requires a full selected-shard run')
        entries = [s for s in plan['shards'] if Path(s['source_relative']).name == args.shard.name]
        if len(entries) != 1:
            raise ValueError('Archive is not uniquely included in the selection plan')
        selected = entries[0]
        expected_scenes = {e['scene_seed']: e for e in selected['episodes']}
        if len(expected_scenes) != 500:
            raise ValueError('Selection plan must specify 500 distinct scenes per shard')
    if args.smoke:
        wanted=set(EPISODES)
        expected_count=2
    else:
        if not DATA_ROOT.is_dir():
            raise ValueError('Create CIS6280_DATA_ROOT on the intended data volume first')
        if not args.out.resolve().is_relative_to(DATA_ROOT.resolve()):
            raise ValueError('Full cache must stay under CIS6280_DATA_ROOT')
        wanted=None
        expected_count=500
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ('episodes','records','.tmp'):
        (args.out/name).mkdir(exist_ok=True)
    lock=(args.out/'run.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another process holds this cache lock')
    started=time.perf_counter()
    done=0
    try:
        emit(args.out,'running',stage='loading_checkpoint',episodes_done=0,expected_episodes=expected_count)
        torch,load_model=import_model()
        torch.set_num_threads(args.threads)
        model,info=load_model(args.model,'cpu')
        if model.cfg.dim!=192 or tuple(model.cfg.image)!=(128,256) or model.cfg.proprio_dim!=0 or model.cfg.action_dim!=125 or model.cfg.context!=3:
            raise ValueError('Checkpoint incompatible with the agreed course interface')
        model.eval().requires_grad_(False)
        device=choose_device(args,torch,model)
        if device=='mps' and not torch.backends.mps.is_available():
            raise ValueError('MPS requested or required by resumed cache but unavailable')
        model.to(device)
        mean,std=np.asarray(info['action_mean'],np.float32),np.asarray(info['action_std'],np.float32)
        if mean.shape!=(25,) or std.shape!=(25,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
            raise ValueError('Invalid checkpoint action statistics')
        initial_encoder=encoder_digest(model)
        emit(args.out,'running',stage='hashing_source_archive',device=device,episodes_done=0,expected_episodes=expected_count)
        archive_hash=sha256_file(args.shard)
        if selected is not None and (archive_hash != selected['source_sha256']
                or args.shard.stat().st_size != selected['source_bytes']):
            raise ValueError('Raw archive differs from pinned released shard')
        config=dict(cache_format='cis6280-aligned-shard-v1',schema_id=SCHEMA['schema_id'],
            schema_sha256=sha256_file(SCHEMA_PATH),source_archive_sha256=archive_hash,
            source_archive_size_bytes=args.shard.stat().st_size,expected_episodes=expected_count,
            encoder=checkpoint_provenance(args.model),encoder_state_sha256=initial_encoder,
            device=device,dtype='float32',torch_version=torch.__version__,numpy_version=np.__version__,
            code_sha256={p.name:sha256_file(p) for p in (Path(__file__),ROOT/'analysis/physical_features.py',ROOT/'analysis/build_aligned_sample.py',ROOT/'analysis/validate_feature_schema.py')},
            context=3,future_blocks=16,stride=5,include_finalization='Retained with masks; not silently used as policy training.',
            action_mean=mean.tolist(),action_std=std.tolist(),latent_normalization='None; raw model.encode outputs',
            target_normalization='Fixed physical-readout-v1 transforms; no fitted normalization')
        if selected is not None:
            config['selection_plan_sha256'] = sha256_file(selection_path)
            config['selected_shard_id'] = selected['id']
        config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        config_path=args.out/'config.json'
        if config_path.exists():
            if json.loads(config_path.read_text())!=config:
                raise ValueError('Resume rejected: processing code, schema, device, checkpoint, or source changed; use a new output directory')
        else:
            atomic_json(config_path,config)
        records=[]
        seen_seeds=set()
        for eid,files in packed_episodes(args.shard,wanted):
            meta,record,hashes=checked_metadata(eid,files)
            if selected is not None:
                expected = expected_scenes.get(meta['scene_seed'])
                if expected != dict(episode_id=eid, scene_seed=meta['scene_seed'], split=meta['split']):
                    raise ValueError('Source episode is outside the fixed shard selection')
            if meta['scene_seed'] in seen_seeds:
                raise ValueError('Duplicate scene seed in the shard')
            seen_seeds.add(meta['scene_seed'])
            resume=load_committed(args.out,eid,hashes,config_hash)
            if resume:
                r,arrays=resume
                state='resumed_verified_episode'
            else:
                emit(args.out,'running',stage='encoding_episode',episode_id=eid,episodes_done=done,
                    expected_episodes=expected_count,device=device,elapsed_seconds=round(time.perf_counter()-started,1))
                arrays,tiled=arrays_from_source(files,meta,record,mean,std)
                arrays['latents']=inference(torch,model,tiled,args.batch,device)
                error=verify_encoding(torch,model,tiled,arrays['latents'],device)
                path,digest=save_episode(args.out,eid,arrays)
                r=episode_record(eid,meta,record,hashes,arrays,path,digest,config_hash,error)
                atomic_json(args.out/'records'/f'{eid}.json',r)
                del tiled
                state='episode_committed'
            records.append(r)
            done+=1
            elapsed=time.perf_counter()-started
            emit(args.out,'running',stage=state,episode_id=eid,episodes_done=done,
                expected_episodes=expected_count,observations_done=sum(r['observations'] for r in records),
                device=device,elapsed_seconds=round(elapsed,1),estimated_remaining_seconds=round(elapsed/done*(expected_count-done),1))
            del arrays,files
        if len(records)!=expected_count:
            raise ValueError(f'Expected {expected_count} episodes, found {len(records)}')
        final_encoder=encoder_digest(model)
        if initial_encoder!=final_encoder or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Frozen model state changed')
        # Recheck every committed checksum before sealing the final manifest.
        for r in records:
            if sha256_file(args.out/r['cache_file'])!=r['cache_sha256']:
                raise ValueError('Cache corruption detected during final audit')
        count=aggregate(records,args.out)
        splits=dict(Counter(r['split'] for r in records))
        expected_splits = selected['splits'] if selected is not None else {'train':394,'val':53,'test':53}
        if not args.smoke and splits != expected_splits:
            raise ValueError('Split counts differ from the source metadata audit')
        if selected is not None and seen_seeds != set(expected_scenes):
            raise ValueError('Selected source scenes are missing')
        manifest=dict(status='verified_complete',schema_id=SCHEMA['schema_id'],config_sha256=config_hash,
            source_shard=str(args.shard.resolve()),checkpoint=str(args.model.resolve()),
            episodes=records,splits=splits,observations=sum(r['observations'] for r in records),
            policy_observations=sum(r['policy_observations'] for r in records),
            policy_transitions=sum(r['policy_transitions'] for r in records),
            policy_windows_context3_future16=sum(r['policy_windows'] for r in records),
            cache_array_bytes=sum(r['cache_bytes'] for r in records),
            train_statistics_policy_observations=count,encoder_state_sha256_after=final_encoder,
            completed_at=utc_now(),elapsed_seconds=round(time.perf_counter()-started,1),
            scope='Small two-episode pipeline test' if args.smoke else 'All 500 episodes of the specified raw shard; no model training or planner evaluation',
            no_rgb_copies=True,temporary_directory=str((args.out/'.tmp').resolve()))
        atomic_json(args.out/'manifest.json',manifest)
        emit(args.out,'verified_complete',stage='final_audit_passed',episodes_done=done,
            expected_episodes=expected_count,observations=manifest['observations'],
            cache_array_bytes=manifest['cache_array_bytes'],device=device,
            elapsed_seconds=manifest['elapsed_seconds'])
    except BaseException as error:
        emit(args.out,'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
             stage='run_stopped',episodes_done=done,error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN)
        lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard',type=Path,default=DEFAULT_SHARD)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--model',type=Path,default=Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'models/jepa/smwm-c3/model.pt')
    parser.add_argument('--device',choices=('auto','cpu','mps'),default='auto')
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--selection-plan',type=Path,
                        help='Fixed selection with pinned source hashes, episode membership and per-shard splits')
    parser.add_argument('--smoke',action='store_true',help='Only the two previously verified sample episodes; permits small local output')
    args=parser.parse_args()
    if args.batch<1 or args.threads<1:
        parser.error('Batch and threads must be positive')
    run(args)


if __name__=='__main__':
    main()

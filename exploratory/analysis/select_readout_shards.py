"""Select four additional shards and audit their metadata without copying data.

The persisted selection is deterministic. Reading TAR headers and small JSON
members verifies actual membership, rather than assuming a seed-to-shard map.
NPZ payload validation and full TAR hashes belong to the subsequent pipeline.
"""
import argparse
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()
PLAN = ROOT/'metadata/readout-five-shard-selection.json'
REVISION = '3709e87e9e00838b96e7854c8db463025fd38b7a'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def split(seed):
    n = int(hashlib.sha256(f'stacking-split-v1/{seed}'.encode()).hexdigest(), 16) % 100
    return 'train' if n < 80 else 'val' if n < 90 else 'test'


def build(data=DATA, out=PLAN):
    data, out = Path(data), Path(out)
    manifest_path = data/'bc-noise-4cube-20k/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    settings = manifest['settings']
    if (len(manifest['episodes']) != 20000 or settings['curriculum_starts'] != 0
            or settings['repeats'] != 1 or len(settings['checkpoints']) != 1
            or settings['conditions'] != ['iid:0.005-0.2,log,z=0.1']):
        raise ValueError('Unexpected collection procedure')
    index = {e['episode_id']: e for e in manifest['episodes']}
    if len(index) != 20000 or len({e['scene_seed'] for e in index.values()}) != 20000:
        raise ValueError('Repeated source episodes/scenes')
    # Published fixed selection supplies the five pinned raw size/hash records.
    pinned = json.loads(PLAN.read_text())
    if pinned['dataset_revision'] != REVISION:
        raise ValueError('Dataset revision changed')
    files = {s['source_relative']: dict(bytes=s['source_bytes'], object_hash=s['source_sha256'])
             for s in pinned['shards']}
    selected = [0] + sorted(random.Random(6280).sample(list(range(1, 40)), 4))
    shards, all_ids, all_seeds = [], set(), set()
    for number in selected:
        relative = f'bc-noise-4cube-20k/episodes-{number:05d}-of-00040.tar'
        source = data/relative
        expected = files[relative]
        if source.stat().st_size != expected['bytes']:
            raise ValueError(f'Incomplete raw shard: {source}')
        entries = {}
        with tarfile.open(source, 'r:') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                parts = member.name.split('/')
                if len(parts) != 3 or parts[0] != 'episodes' or parts[1] not in index:
                    raise ValueError(f'Unexpected archive member: {member.name}')
                eid, filename = parts[1:]
                entry = entries.setdefault(eid, {})
                if filename in entry:
                    raise ValueError('Duplicate TAR member')
                entry[filename] = archive.extractfile(member).read() if filename in ('metadata.json', 'record.json') else member.size
        if len(entries) != 500:
            raise ValueError('Shard must contain exactly 500 whole episodes')
        episodes, outcomes, noise, control, events = [], Counter(), Counter(), [], Counter()
        for eid, members in sorted(entries.items()):
            if set(members) != {'metadata.json', 'record.json', 'observations.npz', 'privileged.npz', 'preview.mp4'}:
                raise ValueError(f'Unexpected source member inventory: {eid}: {set(members)}')
            meta, record = (json.loads(members[n]) for n in ('metadata.json', 'record.json'))
            released = index[eid]
            for key in ('episode_id', 'scene_seed', 'split', 'control_steps', 'execution_status', 'outcome_class'):
                if not (meta[key] == record[key] == released[key]):
                    raise ValueError(f'Release/archive mismatch: {eid}/{key}')
            if (hashlib.sha256(members['metadata.json']).hexdigest() != record['sha256']['metadata']
                    or record['sha256'] != released['sha256']):
                raise ValueError('Metadata/source record checksums differ')
            for key in ('observations', 'privileged'):
                if members[Path(record[key]).name] != record['bytes'][key]:
                    raise ValueError('NPZ member size mismatch')
            seed = meta['scene_seed']
            if seed in all_seeds or eid in all_ids or meta['split'] != split(seed):
                raise ValueError('Scene overlap or incorrect split')
            if (meta.get('start') != {'kind': 'init'} or meta['policy']['kind'] != 'bc'
                    or meta['camera_names'] != ['front', 'side'] or meta['rgb_every'] != 5
                    or meta['action_dt'] != .1):
                raise ValueError('Incompatible episode procedure/interface')
            all_ids.add(eid); all_seeds.add(seed)
            episodes.append(dict(episode_id=eid, scene_seed=seed, split=meta['split']))
            outcomes[meta['outcome_class']] += 1
            noise['zero' if meta['noise']['sampled_sigma'] == 0 else 'positive'] += 1
            control.append(meta['control_steps'])
            events.update({k: int(v > 0) for k, v in record['summary']['event_counts'].items()})
        episodes.sort(key=lambda e: e['scene_seed'])
        shards.append(dict(id=number, name=f'shard-{number:05d}', source_relative=relative,
                           source_sha256=expected['object_hash'], source_bytes=expected['bytes'],
                           episodes=episodes, splits=dict(Counter(e['split'] for e in episodes)),
                           metadata_audit=dict(passed=True, outcomes=dict(outcomes), noise=dict(noise),
                               control_steps_min=min(control), control_steps_max=max(control),
                               episodes_with_events=dict(events), npz_payloads_checked=False)))
        print(f"Metadata checked: shard {number:05d}, 500 scenes, splits={shards[-1]['splits']}", flush=True)
    plan = dict(format='cis6280-readout-five-shards-v1', schema_id='cis6280-physical-readout-v1',
                dataset_revision=REVISION, release_manifest_sha256=digest(manifest_path),
                selection=dict(seed=6280, algorithm='Python random.Random(6280).sample(range(1,40),4), sorted; retain shard 0',
                               shard_ids=selected, additional_ids=selected[1:], outcome_based_selection=False),
                episodes=len(all_ids), splits=dict(Counter(e['split'] for s in shards for e in s['episodes'])),
                shards=shards, first_shard_reused=True,
                training='One new head from scratch; max 40 epochs; no existing-head re-evaluation')
    if out.exists() and json.loads(out.read_text()) != plan:
        raise ValueError('Selection file already differs; preserve/review before changing it')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps(dict(selection=plan['selection'], episodes=plan['episodes'], splits=plan['splits'], out=str(out)), indent=2))
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=PLAN)
    args = parser.parse_args()
    build(args.data_root, args.out)

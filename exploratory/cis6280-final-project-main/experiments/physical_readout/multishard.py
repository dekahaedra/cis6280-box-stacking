"""Load a fixed multi-shard population using the unchanged readout contracts.

No old checkpoint is loaded or evaluated. The original module fits statistics
on the combined training population and trains one new head from scratch.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import readout as r

SHARD_IDS = [0, 2, 8, 17, 22]


def validate_population(records, expected):
    def key(e):
        return e['episode_id'], int(e['scene_seed']), e['split']
    if (len(records) != len(expected) or len({e['episode_id'] for e in records}) != len(records)
            or len({e['scene_seed'] for e in records}) != len(records)
            or {key(e) for e in records} != {key(e) for e in expected}):
        raise ValueError('Cache/selection scene membership differs or contains duplicates')


def cache_metadata(cache, selected, expected_episodes=500):
    """Check population and shared numeric interface without loading NPZ arrays."""
    cache = Path(cache)
    config = json.loads((cache/'config.json').read_text())
    manifest = json.loads((cache/'manifest.json').read_text())
    if (manifest['status'] != 'verified_complete' or config['schema_id'] != r.SCHEMA_ID
            or config['schema_sha256'] != r.SCHEMA_SHA
            or config['encoder']['checkpoint_sha256'] != r.CHECKPOINT_SHA
            or config['encoder_state_sha256'] != r.ENCODER_SHA
            or manifest['encoder_state_sha256_after'] != r.ENCODER_SHA):
        raise ValueError('Incomplete/incompatible frozen-encoder cache')
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (digest != manifest['config_sha256'] or config['source_archive_sha256'] != selected['source_sha256']
            or len(manifest['episodes']) != expected_episodes):
        raise ValueError('Cache provenance differs from fixed selection')
    validate_population(manifest['episodes'], selected['episodes'])
    counts = dict(Counter(e['split'] for e in manifest['episodes']))
    if counts != selected['splits'] or counts != manifest['splits']:
        raise ValueError('Cache split counts differ')
    interface = {k: config[k] for k in ('schema_sha256', 'encoder_state_sha256', 'context',
        'future_blocks', 'stride', 'dtype', 'action_mean', 'action_std',
        'latent_normalization', 'target_normalization')}
    return config, manifest, interface


def load_caches(root, splits=('train', 'val'), expected_shard_ids=None, expected_per_shard=500):
    root = Path(root)
    plan_path = root/'selection.json'
    plan = json.loads(plan_path.read_text())
    ids = SHARD_IDS if expected_shard_ids is None else list(expected_shard_ids)
    if (plan['format'] != 'cis6280-readout-five-shards-v1'
            or plan['selection']['shard_ids'] != ids or [s['id'] for s in plan['shards']] != ids
            or len(set(ids)) != len(ids) or plan['episodes'] != expected_per_shard*len(ids)):
        raise ValueError('Wrong multi-shard selection')
    episodes, provenance, records, interfaces = [], [], [], []
    for selected in plan['shards']:
        if selected['name'] != f"shard-{selected['id']:05d}":
            raise ValueError('Unsafe/noncanonical shard name')
        cache = r.safe_child(root, selected['name'])
        _, manifest, interface = cache_metadata(cache, selected, expected_per_shard)
        loaded, checked = r.load_cache(cache, splits=splits, expected_episodes=expected_per_shard)
        episodes.extend(loaded); records.extend(manifest['episodes']); interfaces.append(interface)
        provenance.append(dict(id=selected['id'], name=selected['name'], **checked))
    if any(i != interfaces[0] for i in interfaces):
        raise ValueError('Shards use different encoder/target/action interfaces')
    validate_population(records, [e for s in plan['shards'] for e in s['episodes']])
    counts = dict(Counter(e['split'] for e in records))
    if counts != plan['splits']:
        raise ValueError('Combined split counts differ from selection')
    return episodes, dict(format='cis6280-multi-shard-readout-v1',
        selection_sha256=r.sha256(plan_path), shard_ids=ids, shards=provenance,
        checkpoint_sha256=r.CHECKPOINT_SHA, schema_sha256=r.SCHEMA_SHA,
        split_episodes=counts, loaded_splits=list(splits), episode_hashes_verified=len(records),
        training='One new head from scratch; original checkpoint not loaded/evaluated')

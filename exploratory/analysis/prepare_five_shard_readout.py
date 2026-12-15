"""Package the five verified processed caches on FriendlyPum for Colab.

No RGB, TAR archives, old head, or model checkpoints are included. One combined
archive simplifies uploading and verifies the exact fixed selection in Colab.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'cis6280-final-project-main/experiments/physical_readout'))
import multishard as m
from select_readout_shards import DATA, PLAN

DEFAULT_OUT = DATA/'colab/physical-readout-five-shards.zip'


def package(data_root=DATA, plan_path=PLAN, out=DEFAULT_OUT, expected_per_shard=500):
    data_root, plan_path, out = Path(data_root), Path(plan_path), Path(out)
    plan = json.loads(plan_path.read_text())
    if plan['selection']['shard_ids'] != m.SHARD_IDS or plan['episodes'] != expected_per_shard*5:
        raise ValueError('Unexpected five-shard selection')
    out = out.resolve()
    if out.is_relative_to((data_root/'processed').resolve()):
        raise ValueError('Keep upload archive outside processed caches')
    files, hashes, records, interfaces = [], {}, [], []
    for selected in plan['shards']:
        name = selected['name']
        if name != f"shard-{selected['id']:05d}":
            raise ValueError('Unsafe cache path')
        cache = data_root/'processed/physical-readout-v1'/name
        _, manifest, interface = m.cache_metadata(cache, selected, expected_per_shard)
        interfaces.append(interface); records.extend(manifest['episodes'])
        hashes[name] = m.r.sha256(cache/'manifest.json')
        for filename in ['manifest.json', 'config.json', 'train-statistics.json']:
            files.append((cache/filename, f'{name}/{filename}'))
        for record in manifest['episodes']:
            source = m.r.safe_child(cache, record['cache_file'])
            if source.stat().st_size != record['cache_bytes'] or m.r.sha256(source) != record['cache_sha256']:
                raise ValueError(f'Cache payload checksum mismatch: {source.name}')
            files.append((source, f"{name}/{record['cache_file']}"))
    if any(i != interfaces[0] for i in interfaces):
        raise ValueError('Numeric interfaces differ between shards')
    m.validate_population(records, [e for s in plan['shards'] for e in s['episodes']])
    sidecar = out.with_suffix(out.suffix+'.sha256.json')
    if out.exists() or sidecar.exists():
        if out.is_file() and sidecar.is_file():
            prior = json.loads(sidecar.read_text())
            if (prior.get('selection_sha256') == m.r.sha256(plan_path)
                    and prior.get('cache_manifest_sha256') == hashes
                    and out.stat().st_size == prior['bytes'] and m.r.sha256(out) == prior['sha256']):
                print('Verified existing upload archive; preserving it.', flush=True)
                return prior
        raise FileExistsError('Existing archive/sidecar differs; preserve it and choose another --out')
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name+'.partial')
    if partial.exists():
        raise FileExistsError(f'Incomplete upload archive exists: inspect/remove {partial}')
    try:
        with zipfile.ZipFile(partial, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
            z.write(plan_path, 'selection.json')
            for source, name in files:
                z.write(source, name)
        with zipfile.ZipFile(partial) as z:
            if z.testzip() is not None:
                raise IOError('Upload archive failed CRC verification')
        report = dict(filename=out.name, bytes=partial.stat().st_size, sha256=m.r.sha256(partial),
            episodes=plan['episodes'], shard_ids=m.SHARD_IDS, archived_files=1+len(files),
            selection_sha256=m.r.sha256(plan_path), cache_manifest_sha256=hashes,
            split_episodes=plan['splits'], includes_raw_rgb=False)
        os.replace(partial, out)
        m.r.atomic_json(sidecar, report)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise
    print(json.dumps(dict(archive=str(out), sidecar=str(sidecar), **report), indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    package(args.data_root, args.plan, args.out)

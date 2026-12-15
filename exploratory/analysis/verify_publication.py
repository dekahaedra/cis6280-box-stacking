"""Read-only integrity checks for published code, heads, manifests and notebooks."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT/'cis6280-final-project-main'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    manifest = json.loads((ROOT/'metadata/runtime-bundles.json').read_text())
    members = 0
    for name, expected in manifest['bundles'].items():
        path = REPO/name
        assert path.stat().st_size == expected['bytes'] and digest(path.read_bytes()) == expected['sha256'], name
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            hashes = json.loads(archive.read('bundle-manifest.json'))
            for member, entry in hashes['files'].items():
                p = PurePosixPath(member)
                assert not p.is_absolute() and '..' not in p.parts, member
                value = archive.read(member)
                assert len(value) == entry['bytes'] and digest(value) == entry['sha256'], (name, member)
                members += 1
            assert digest(archive.read('trained-readout.pt')) == hashes['head_sha256']
    for name, expected in manifest['notebooks'].items():
        path = REPO/name
        assert digest(path.read_bytes()) == expected, name
        notebook = json.loads(path.read_text())
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                assert not cell.get('outputs') and cell.get('execution_count') is None
                ast.parse(''.join(cell['source']), filename=f'{name}#cell-{i+1}')
        text = path.read_text()
        # Evaluation notebooks embed the required immutable bundle's digest.
        if name.startswith('evaluate_'):
            assert any(record['sha256'] in text for record in manifest['bundles'].values()), name
    with zipfile.ZipFile(REPO/'physical-planning-candidates32-colab-bundle.zip') as archive:
        source_count = 0
        for member in archive.namelist():
            if member.endswith('.py'):
                assert (REPO/member).read_bytes() == archive.read(member), member
                source_count += 1
        assert (REPO/'trained-readout.pt').read_bytes() == archive.read('trained-readout.pt')
    assert (ROOT/'structured-feature-schema.json').read_bytes() == (REPO/'structured-feature-schema.json').read_bytes()
    plan = json.loads((ROOT/'metadata/readout-five-shard-selection.json').read_text())
    ids = [0]+sorted(random.Random(6280).sample(list(range(1, 40)), 4))
    assert plan['selection']['shard_ids'] == ids == [0, 2, 8, 17, 22]
    rows = [e for s in plan['shards'] for e in s['episodes']]
    assert len(rows) == len({e['scene_seed'] for e in rows}) == len({e['episode_id'] for e in rows}) == 2500
    assert dict(Counter(e['split'] for e in rows)) == plan['splits'] == {'train':2033,'val':242,'test':225}
    for path in (ROOT/'analysis').glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    print(json.dumps(dict(passed=True, bundles=len(manifest['bundles']), verified_bundle_members=members,
        notebooks=len(manifest['notebooks']), source_files_identical_to_latest_frozen_runtime=source_count,
        fixed_shards=ids, episodes=len(rows), new_training_or_evaluation=False), indent=2))


if __name__ == '__main__':
    verify()

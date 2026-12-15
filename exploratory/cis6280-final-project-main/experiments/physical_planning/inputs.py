"""Download only pinned evaluation inputs, with checksums and Drive reuse."""
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request

from assignment.training.planning.journal import atomic_json, digest

MODEL_REPO = 'YongYong/cis6280-stack-world-models-v2'
MODEL_REV = '4719eb832d8aea448aae9e4eb79f219ca73452f4'
DATA_REPO = 'YongYong/cis6280-stack-datasets-v2'
DATA_REV = '3709e87e9e00838b96e7854c8db463025fd38b7a'
FILES = {
    'world-model.pt': dict(repo=MODEL_REPO, revision=MODEL_REV, kind='models',
        filename='jepa/smwm-c3/model.pt', sha256='26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'),
    'policy.pt': dict(repo=MODEL_REPO, revision=MODEL_REV, kind='models',
        filename='policy/df-smwm-c1-sigma04/policy.pt', sha256=None),
    'goals.npz': dict(repo=DATA_REPO, revision=DATA_REV, kind='datasets',
        filename='goals/scripted-val300-every80/goals.npz', sha256='806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965'),
}


def remote_hash(item):
    """Resolve missing policy LFS SHA from content at the *pinned* revision."""
    api = f'https://huggingface.co/api/{item["kind"]}/{item["repo"]}/revision/{item["revision"]}?blobs=true'
    try:
        with urllib.request.urlopen(api, timeout=60) as response:
            meta = json.load(response)
        row = next(r for r in meta['siblings'] if r['rfilename'] == item['filename'])
        lfs = row.get('lfs') or {}
        value = lfs.get('sha256') or lfs.get('oid')
        if value and re.fullmatch(r'[0-9a-f]{64}', value):
            return value
    except (OSError, ValueError, KeyError, StopIteration):
        pass
    prefix = 'datasets/' if item['kind'] == 'datasets' else ''
    raw = f'https://huggingface.co/{prefix}{item["repo"]}/raw/{item["revision"]}/{item["filename"]}'
    with urllib.request.urlopen(raw, timeout=60) as response:
        pointer = response.read(4096).decode('ascii')
    match = re.search(r'^oid sha256:([0-9a-f]{64})$', pointer, re.MULTILINE)
    if not match:
        raise ValueError('Cannot resolve pinned policy SHA256; do not use an unverified checkpoint')
    return match.group(1)


def prepare(local, persistent):
    local, persistent = Path(local), Path(persistent)
    local.mkdir(parents=True, exist_ok=True); persistent.mkdir(parents=True, exist_ok=True)
    previous = persistent/'input-provenance.json'
    manifest = json.loads(previous.read_text()) if previous.exists() else {}
    for name, item in FILES.items():
        description = dict(item)
        saved = manifest.get(name)
        if saved and any(saved.get(k) != v for k, v in item.items() if k != 'sha256'):
            raise ValueError('Drive input provenance does not match the pinned release')
        expected = item['sha256'] or (saved or {}).get('sha256') or remote_hash(item)
        if not re.fullmatch(r'[0-9a-f]{64}', expected):
            raise ValueError('Malformed input checksum')
        description['sha256'] = expected
        stored, target = persistent/name, local/name
        if not stored.exists() or digest(stored) != expected:
            prefix = 'datasets/' if item['kind'] == 'datasets' else ''
            url = f'https://huggingface.co/{prefix}{item["repo"]}/resolve/{item["revision"]}/{item["filename"]}'
            tmp = local/(name+'.download')
            print('Downloading pinned', item['filename'], flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open('wb') as f:
                shutil.copyfileobj(response, f)
            if digest(tmp) != expected:
                raise ValueError(f'Bad download checksum: {name}')
            staged = stored.with_name(stored.name+'.tmp')
            shutil.copy2(tmp, staged)
            os.replace(staged, stored)
            os.replace(tmp, target)
        if not target.exists() or digest(target) != expected:
            shutil.copy2(stored, target)
        if digest(target) != expected:
            raise ValueError(f'Bad runtime input checksum: {name}')
        description['bytes'] = target.stat().st_size
        manifest[name] = description
        atomic_json(previous, manifest)
    return manifest

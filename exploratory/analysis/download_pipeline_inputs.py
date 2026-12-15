"""Download the fixed raw shard selection and frozen encoder; never train/evaluate."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REV = '4719eb832d8aea448aae9e4eb79f219ca73452f4'
MODEL_SHA = '26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))))
    parser.add_argument('--shards', nargs='+', type=int, choices=[0, 2, 8, 17, 22], default=[0, 2, 8, 17, 22])
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    data = args.data_root.expanduser().resolve()
    data.mkdir(parents=True, exist_ok=True)
    plan = json.loads((ROOT/'metadata/readout-five-shard-selection.json').read_text())
    for entry in plan['shards']:
        if entry['id'] not in args.shards:
            continue
        path = Path(hf_hub_download(repo_id='YongYong/cis6280-stack-datasets-v2', repo_type='dataset',
            revision=plan['dataset_revision'], filename=entry['source_relative'], local_dir=data))
        if path.stat().st_size != entry['source_bytes'] or digest(path) != entry['source_sha256']:
            raise ValueError(f'Raw shard size/hash mismatch: {entry["id"]}')
        print('Verified raw shard', entry['id'], flush=True)
    manifest = Path(hf_hub_download(repo_id='YongYong/cis6280-stack-datasets-v2', repo_type='dataset',
        revision=plan['dataset_revision'], filename='bc-noise-4cube-20k/manifest.json', local_dir=data))
    if digest(manifest) != plan['release_manifest_sha256']:
        raise ValueError('Released manifest hash mismatch')
    model = Path(hf_hub_download(repo_id='YongYong/cis6280-stack-world-models-v2', revision=MODEL_REV,
        filename='jepa/smwm-c3/model.pt', local_dir=data/'models'))
    if digest(model) != MODEL_SHA:
        raise ValueError('Frozen encoder hash mismatch')
    print('Verified frozen model:', model, flush=True)
    print('Downloads complete; no preprocessing, training or evaluation was launched.', flush=True)


if __name__ == '__main__':
    main()

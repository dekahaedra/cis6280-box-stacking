"""Package the already-processed first shard for a one-time Google Drive upload.

Run in the user's terminal: this session cannot write to FriendlyPum.
No raw images, raw TARs, models, download caches, or temporary files are copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'processed/physical-readout-v1/shard-00000'
DEFAULT_OUT = Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'colab/physical-readout-first-shard.zip'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def package(cache, out, expected_episodes=500):
    cache, out = Path(cache).resolve(), Path(out).resolve()
    if out.is_relative_to(cache):
        raise ValueError('Keep the upload archive outside the processed cache')
    manifest = json.loads((cache/'manifest.json').read_text())
    if manifest['status'] != 'verified_complete' or len(manifest['episodes']) != expected_episodes:
        raise ValueError('Expected the completed first-shard cache')
    files = ['manifest.json', 'config.json', 'train-statistics.json']
    files += [r['cache_file'] for r in manifest['episodes']]
    for r in manifest['episodes']:
        p = (cache/r['cache_file']).resolve()
        if not p.is_relative_to(cache) or p.stat().st_size != r['cache_bytes'] or digest(p) != r['cache_sha256']:
            raise ValueError(f'Invalid cache file: {r["cache_file"]}')
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix(out.suffix+'.sha256.json').exists():
        raise FileExistsError('Upload archive/sidecar exists; keep it or choose a new --out filename')
    tmp = out.with_name(out.name+'.partial')
    if tmp.exists():
        raise FileExistsError(f'Old partial archive exists; inspect/remove it first: {tmp}')
    try:
        # NPZ payloads are already compressed; ZIP_STORED avoids wasted compression.
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for name in files:
                z.write(cache/name, 'shard-00000/'+name)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise IOError('Archive CRC verification failed')
        report = dict(filename=out.name, bytes=tmp.stat().st_size, sha256=digest(tmp),
                      episodes=expected_episodes, archived_files=len(files),
                      cache_manifest_sha256=digest(cache/'manifest.json'))
        os.replace(tmp, out)
        sidecar = out.with_suffix(out.suffix+'.sha256.json')
        sidecar.write_text(json.dumps(report, indent=2)+'\n')
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    print(json.dumps(dict(archive=str(out), sidecar=str(sidecar), **report), indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    package(args.cache, args.out)

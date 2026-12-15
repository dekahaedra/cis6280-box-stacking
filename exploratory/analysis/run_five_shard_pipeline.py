"""External-drive-only orchestration: four new caches, source audits, upload ZIP.

Run through run_five_shards.sh in the user's terminal. No training is launched.
The first cache is checked and reused, never sent to the preprocessing writer.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'cis6280-final-project-main/experiments/physical_readout'))
import multishard as m
from select_readout_shards import DATA, PLAN, digest
from prepare_five_shard_readout import package


def run(data_root=DATA, plan_path=PLAN, model=None):
    data_root, plan_path = Path(data_root).resolve(), Path(plan_path).resolve()
    if not DATA.is_dir() or not data_root.is_relative_to(DATA.resolve()):
        raise ValueError('Create CIS6280_DATA_ROOT; full outputs must stay within that data directory')
    model = Path(model) if model is not None else data_root/'models/jepa/smwm-c3/model.pt'
    plan = json.loads(plan_path.read_text())
    if plan['selection']['shard_ids'] != m.SHARD_IDS or plan['episodes'] != 2500:
        raise ValueError('Unexpected fixed selection')
    if digest(data_root/'bc-noise-4cube-20k/manifest.json') != plan['release_manifest_sha256']:
        raise ValueError('Released dataset manifest changed since metadata audit')
    work = data_root/'processed/physical-readout-v1/five-shard-run'
    work.mkdir(parents=True, exist_ok=True)
    lock = (work/'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    first = data_root/'processed/physical-readout-v1/shard-00000'
    original_first_hash = digest(first/'manifest.json')
    _, first_manifest, _ = m.cache_metadata(first, plan['shards'][0])
    if len(first_manifest['episodes']) != 500:
        raise ValueError('First cache is unavailable/incomplete')
    if shutil.disk_usage(data_root).free < 8*1024**3:
        raise ValueError('Allow at least 8 GiB free for caches, upload ZIP and temporary files')
    started = time.monotonic()

    def status(stage, **fields):
        row = dict(stage=stage, elapsed_seconds=round(time.monotonic()-started, 1),
                   pid=os.getpid(), selection_sha256=digest(plan_path), **fields)
        m.r.atomic_json(work/'progress.json', row)
        print(json.dumps(row), flush=True)

    try:
        selected_copy = work/'selection.json'
        if selected_copy.exists() and selected_copy.read_bytes() != plan_path.read_bytes():
            raise ValueError('External run has a different selection')
        if not selected_copy.exists():
            shutil.copy2(plan_path, selected_copy)
        status('first_shard_reused', shard=0)
        for selected in plan['shards'][1:]:
            cache = data_root/'processed/physical-readout-v1'/selected['name']
            if (cache/'manifest.json').exists():
                m.cache_metadata(cache, selected)
                status('reuse_completed_cache', shard=selected['id'])
            else:
                status('preprocessing', shard=selected['id'])
                subprocess.run([sys.executable, '-u', str(ROOT/'analysis/build_shard_cache.py'),
                    '--shard', str(data_root/selected['source_relative']), '--out', str(cache),
                    '--selection-plan', str(plan_path), '--model', str(model), '--device', 'auto', '--batch', '8', '--threads', '4'], check=True)
                m.cache_metadata(cache, selected)
            status('source_backed_audit', shard=selected['id'])
            subprocess.run([sys.executable, '-u', str(ROOT/'analysis/verify_shard_cache.py'),
                '--cache', str(cache), '--selection-plan', str(plan_path),
                '--report', str(cache/'source-verification.json')], check=True)
            status('shard_verified', shard=selected['id'])
        if digest(first/'manifest.json') != original_first_hash:
            raise ValueError('Original first-shard manifest changed during preprocessing')
        status('packaging_upload')
        result = package(data_root, plan_path, data_root/'colab/physical-readout-five-shards.zip')
        report = dict(status='verified_complete', shard_ids=m.SHARD_IDS, episodes=2500,
            split_episodes=plan['splits'], selection_sha256=digest(plan_path),
            first_shard_manifest_sha256=original_first_hash, first_shard_untouched=True,
            new_source_audits={s['name']: digest(data_root/'processed/physical-readout-v1'/s['name']/'source-verification.json')
                               for s in plan['shards'][1:]}, upload=result,
            elapsed_seconds=round(time.monotonic()-started, 1),
            training_started=False, old_head_evaluated=False)
        m.r.atomic_json(work/'complete.json', report)
        status('verified_complete', episodes=2500, archive=str(data_root/'colab'/result['filename']))
        print('READY: upload the ZIP and its .sha256.json sidecar from cis6280-data/colab/ to My Drive/CIS6280/data/.', flush=True)
        return report
    except BaseException as error:
        status('interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    run(args.data_root, args.plan, args.model)

"""Optional per-episode resume for the official evaluator; no metric changes."""
import hashlib
import json
import os
from pathlib import Path
import platform
from contextlib import contextmanager
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def provenance(checkpoint, world_model, goals, config, workers, gpus):
    """Pin content, software, and device for honest resume/timing comparisons."""
    import torch
    import mujoco
    import numpy as np
    root = Path(__file__).resolve().parents[3]
    code = {}
    for folder in ('assignment', 'cube_pick', 'experiments/physical_readout'):
        for p in sorted((root/folder).rglob('*.py')):
            code[str(p.relative_to(root))] = digest(p)
    assets = root/'assets/sharpa/manifest.json'
    if assets.exists():
        code['assets/sharpa/manifest.json'] = digest(assets)
    for p in sorted((root/'assets').glob('*.json')):
        code[str(p.relative_to(root))] = digest(p)
    paths = dict(policy=checkpoint, world_model=world_model, goals=goals,
                 readout=config.get('readout_path'))
    return dict(files={k: digest(v) for k, v in paths.items() if v}, code=code,
                software=dict(python=platform.python_version(), torch=str(torch.__version__),
                              numpy=np.__version__, mujoco=mujoco.__version__, cuda=torch.version.cuda),
                gpu_names=[torch.cuda.get_device_name(i) for i in gpus], workers=workers, gpus=gpus)


class Journal:
    def __init__(self, path, contract):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.contract, self.fingerprint = contract, fingerprint(contract)
        header = self.path/'contract.json'
        expected = dict(fingerprint=self.fingerprint, contract=contract)
        if header.exists():
            if json.loads(header.read_text()) != expected:
                raise ValueError('Resume rejected: scene/config/code/weights/software/GPU contract changed')
        elif any(self.path.glob('episode-*.json')):
            raise ValueError('Resume rejected: records exist without a contract')
        else:
            atomic_json(header, expected)
        self.allowed = set(contract['scene_seeds'])

    def load(self):
        rows = {}
        for p in sorted(self.path.glob('episode-*.json')):
            record = json.loads(p.read_text())
            row = record['episode']
            seed = row['scene_seed']
            if (record['fingerprint'] != self.fingerprint or record['sha256'] != fingerprint(row)
                    or seed not in self.allowed or p.name != f'episode-{seed}.json' or seed in rows):
                raise ValueError(f'Invalid resume record: {p.name}')
            rows[seed] = row
        return rows

    def save(self, row):
        if row['scene_seed'] not in self.allowed:
            raise ValueError('Episode is outside this run')
        atomic_json(self.path/f'episode-{row["scene_seed"]}.json',
                    dict(fingerprint=self.fingerprint, sha256=fingerprint(row), episode=row))

    @contextmanager
    def writer(self):
        """Local OS lock; Drive FUSE need not implement flock.

        Locks release on process death. Never run separate Colab runtimes against
        the same Drive directory; this lock protects one runtime only.
        """
        import fcntl
        key = hashlib.sha256(str(self.path.resolve()).encode()).hexdigest()
        lock = Path(tempfile.gettempdir())/f'cis6280-evaluation-{key}.lock'
        with lock.open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another evaluator is still writing this run; do not restart concurrently') from error
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def collect(pool, jobs, journal):
    """Call the *unchanged official* run_episode and persist returned episodes.

    Results are returned in the original scene order, regardless of completion
    order. Completed records survive a runtime interruption; only unfinished
    episodes are replayed. Errors propagate rather than becoming zero scores.
    """
    from concurrent.futures import as_completed
    from assignment.training.planning.evaluate import run_episode
    rows = journal.load()
    seeds = [job[4] for job in jobs]
    if len(seeds) != len(set(seeds)) or set(seeds) != journal.allowed:
        raise ValueError('Jobs and journal scenes differ')
    todo = [job for job in jobs if job[4] not in rows]
    print(json.dumps(dict(stage='resume', completed=len(rows), remaining=len(todo), total=len(jobs))), flush=True)
    tasks = {pool.submit(run_episode, job): job[4] for job in todo}
    start = time.monotonic()
    try:
        for future in as_completed(tasks):
            seed = tasks[future]
            row = future.result()
            if row['scene_seed'] != seed:
                raise ValueError('Worker returned the wrong episode')
            journal.save(row)
            rows[seed] = row
            print(json.dumps(dict(stage='episode', scene_seed=seed, completed=len(rows), total=len(jobs),
                                  max_placed=row['max_placed'], agent_s=row['agent_s'],
                                  elapsed_s=round(time.monotonic()-start, 1))), flush=True)
    except BaseException:
        for future in tasks:
            future.cancel()
        raise
    return [rows[seed] for seed in seeds]

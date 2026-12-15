"""GPU-flexible journaling for the full-validation wrapper only.

The original evaluator/controller and its strict Journal remain unchanged.
Original headers/episode records are never migrated or rewritten. New records
reference content-addressed actual execution contexts, allowing mixed devices
without attributing old measurements to the last GPU used.
"""
import copy
import json
from pathlib import Path
from unittest.mock import patch

from assignment.training.planning import journal as j

POLICY = 'gpu-flexible-v1'


def scientific_contract(contract):
    value = copy.deepcopy(contract)
    value['provenance'].pop('gpu_names', None)
    value['provenance'].pop('gpus', None)
    return value


def require_compatible(original, current):
    if scientific_contract(original) != scientific_contract(current):
        raise ValueError('Resume rejected: scene/config/code/weights/software/workers contract changed; '
                         'only GPU model/device IDs may differ in this full-validation run')


class GPUJournal(j.Journal):
    def __init__(self, path, contract):
        self.execution_provenance = copy.deepcopy(contract['provenance'])
        header = Path(path)/'contract.json'
        original = contract
        if header.exists():
            saved = json.loads(header.read_text())
            original = saved['contract']
            if saved['fingerprint'] != j.fingerprint(original):
                raise ValueError('Invalid original journal contract fingerprint')
            require_compatible(original, contract)
        super().__init__(path, original)

    def load(self):
        rows = super().load()
        execution_contexts(self.path, list(rows.values()))
        return rows

    def save(self, row):
        if row['scene_seed'] not in self.allowed:
            raise ValueError('Episode is outside this run')
        context_id = j.fingerprint(self.execution_provenance)
        folder = self.path/'execution-contexts'
        folder.mkdir(exist_ok=True)
        path = folder/f'{context_id}.json'
        if path.exists():
            if json.loads(path.read_text()) != self.execution_provenance:
                raise ValueError('Execution context content changed')
        else:
            j.atomic_json(path, self.execution_provenance)
        j.atomic_json(self.path/f'episode-{row["scene_seed"]}.json',
            dict(fingerprint=self.fingerprint, sha256=j.fingerprint(row), episode=row,
                 execution_context=context_id))


def execution_contexts(path, rows):
    """Validate actual contexts; legacy records inherit their immutable header."""
    path = Path(path)
    header = json.loads((path/'contract.json').read_text())
    original = header['contract']
    if header['fingerprint'] != j.fingerprint(original):
        raise ValueError('Invalid original journal contract fingerprint')
    legacy = original['provenance']
    contexts, assignments = {}, {}
    records_exist = any(path.glob('episode-*.json'))
    for row in rows:
        record_path = path/f'episode-{row["scene_seed"]}.json'
        if records_exist:
            record = json.loads(record_path.read_text())
            if (record['fingerprint'] != header['fingerprint'] or record['episode'] != row
                    or record['sha256'] != j.fingerprint(row)):
                raise ValueError('Episode report differs from original journal record')
            context_id = record.get('execution_context')
        else:
            # Historical complete-report validation also supports legacy report
            # archives without individual rows. No unfinished run uses this path.
            context_id = None
        if context_id is None:
            context = legacy
            context_id = j.fingerprint(context)
        else:
            if not isinstance(context_id, str) or len(context_id) != 64 or any(c not in '0123456789abcdef' for c in context_id):
                raise ValueError('Invalid execution context ID')
            context = json.loads((path/'execution-contexts'/f'{context_id}.json').read_text())
            if j.fingerprint(context) != context_id:
                raise ValueError('Execution context hash differs')
            require_compatible(original, dict(original, provenance=context))
        contexts[context_id] = context
        assignments[str(row['scene_seed'])] = context_id
    return dict(execution_contexts=contexts, episode_execution_contexts=assignments)


def main():
    # Only this fresh full-validation subprocess installs the adapter. Worker
    # simulation, agent timing and the original evaluator's loop are unchanged.
    from assignment.training.planning import evaluate
    instances = []

    class ActiveJournal(GPUJournal):
        def __init__(self, path, contract):
            super().__init__(path, contract)
            instances.append(self)

    with patch.object(j, 'Journal', ActiveJournal):
        evaluate.main()
    for journal in instances:
        # Report discovery is confined to the explicit original --out-dir.
        import sys
        out = Path(sys.argv[sys.argv.index('--out-dir')+1])
        for path in out.glob('*.json'):
            report = json.loads(path.read_text())
            if report.get('resume_contract') != journal.fingerprint:
                continue
            report.update(execution_contexts(journal.path, report['episodes']),
                          resume_policy=POLICY,
                          provenance_scope='provenance is the last invocation; execution_contexts and episode_execution_contexts identify actual episode devices')
            j.atomic_json(path, report)


if __name__ == '__main__':
    main()

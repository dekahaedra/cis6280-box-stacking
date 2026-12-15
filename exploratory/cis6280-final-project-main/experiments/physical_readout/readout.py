"""First-shard causal physical readout. No simulator or policy dependencies.

Inputs are raw frozen-encoder latents only. Targets are the 59-D v1 schema.
Run the accompanying notebook for the supported Colab workflow.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA_ID = 'cis6280-physical-readout-v1'
SCHEMA_SHA = '07a4371a3cce5c420b21b119579b93f5fe2a3627b15eb8d49ef4a4def81befc6'
CHECKPOINT_SHA = '26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'
ENCODER_SHA = '619014f375f53e983396640f38a7498ee3f93c5ea1bae109fd21449e811db840'
PAIRS = [(i, j) for i in range(4) for j in range(4) if i != j]
GROUPS = {
    'hand': list(range(3)),
    'center': [3+11*i+j for i in range(4) for j in range(3)],
    'extent': [3+11*i+j for i in range(4) for j in range(3, 6)],
    'linear_speed': [3+11*i+6 for i in range(4)],
    'angular_speed': [3+11*i+7 for i in range(4)],
    'table_support': [3+11*i+8 for i in range(4)],
    'hand_contact': [3+11*i+9 for i in range(4)],
    'ground_contact': [3+11*i+10 for i in range(4)],
    'box_support': list(range(47, 59)),
}
CONTINUOUS_GROUPS = list(GROUPS)[:5]
BINARY_GROUPS = list(GROUPS)[5:]
CONT = sum((GROUPS[k] for k in CONTINUOUS_GROUPS), [])
BINARY = sum((GROUPS[k] for k in BINARY_GROUPS), [])
NONNEG = GROUPS['extent']+GROUPS['linear_speed']+GROUPS['angular_speed']
# Each row maps predicted slot i to source target slot permutation[i]. Both
# support graph axes follow that same permutation. Hand coordinates stay fixed.
PERMUTATIONS = list(itertools.permutations(range(4)))
PERM_INDEX = torch.tensor([
    list(range(3)) + [3+11*p[i]+j for i in range(4) for j in range(11)]
    + [47+PAIRS.index((p[i], p[j])) for i, j in PAIRS]
    for p in PERMUTATIONS
], dtype=torch.long)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def safe_child(root, relative):
    root = Path(root).resolve()
    path = (root/relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Unsafe cache path')
    return path


def load_cache(root, splits=('train', 'val'), expected_episodes=500):
    """Hash every committed episode; load requested splits, never test by default.

    This validates the *processed* contract, not a new audit against the raw TAR.
    No outcome/noise filters; post-policy observations are retained but excluded
    by the dataset below. Config hashing follows the producer's serialization.
    """
    root = Path(root)
    config = json.loads((root/'config.json').read_text())
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['status'] != 'verified_complete' or config['schema_id'] != SCHEMA_ID:
        raise ValueError('A completed v1 cache is required')
    if config['schema_sha256'] != SCHEMA_SHA or config['encoder']['checkpoint_sha256'] != CHECKPOINT_SHA:
        raise ValueError('Schema/checkpoint mismatch')
    if config['encoder_state_sha256'] != ENCODER_SHA or manifest['encoder_state_sha256_after'] != ENCODER_SHA:
        raise ValueError('Frozen encoder fingerprint mismatch')
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != manifest['config_sha256']:
        raise ValueError('Cache configuration checksum mismatch')
    records = manifest['episodes']
    if len(records) != expected_episodes or len({r['scene_seed'] for r in records}) != len(records):
        raise ValueError('Wrong episode count or duplicate scene seeds')
    if len({r['episode_id'] for r in records}) != len(records):
        raise ValueError('Duplicate episode IDs')
    if len({r['cache_file'] for r in records}) != len(records):
        raise ValueError('Duplicate episode files')
    episodes = []
    for i, r in enumerate(records):
        path = safe_child(root, r['cache_file'])
        if path.stat().st_size != r['cache_bytes'] or sha256(path) != r['cache_sha256']:
            raise ValueError(f'Corrupt cache: {path.name}')
        bucket = int(hashlib.sha256(f'stacking-split-v1/{r["scene_seed"]}'.encode()).hexdigest(), 16) % 100
        split = 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'
        if r['split'] != split or r['config_sha256'] != manifest['config_sha256']:
            raise ValueError('Invalid split or episode configuration')
        if split in splits:
            keys = ['latents', 'structured_targets', 'observation_policy_domain',
                    'policy_transition_mask', 'next_row_index', 'raw_observation_step',
                    'action_valid_mask', 'agent_action_mask', 'actions_normalized',
                    'policy_window_start']
            with np.load(path, allow_pickle=False) as f:
                e = {k: f[k] for k in keys}
            n = r['observations']
            if e['latents'].shape != (n, 192) or e['structured_targets'].shape != (n, 59):
                raise ValueError('Wrong feature shape')
            for key in ('latents', 'structured_targets', 'actions_normalized'):
                if e[key].dtype != np.float32 or not np.isfinite(e[key]).all():
                    raise ValueError(f'Invalid {key}')
            y, step = e['structured_targets'], e['raw_observation_step']
            if not np.isin(y[:, BINARY], [0, 1]).all() or (y[:, NONNEG] < 0).any():
                raise ValueError('Invalid physical target values')
            policy = step <= r['control_steps']
            m = int(policy.sum())
            if not np.array_equal(policy, e['observation_policy_domain']) or not policy[:m].all() or policy[m:].any():
                raise ValueError('Policy observation mask is not a valid prefix')
            if not np.array_equal(step[:m], np.arange(m)*5):
                raise ValueError('Nonconsecutive policy observations')
            transitions = e['policy_transition_mask']
            expected = np.arange(n) < (m-1)
            if not np.array_equal(transitions, expected):
                raise ValueError('Policy transition boundary mismatch')
            if not e['agent_action_mask'][transitions].all() or not e['action_valid_mask'][transitions].all():
                raise ValueError('Finalization/padding entered a policy transition')
            if not np.array_equal(e['next_row_index'][transitions], np.flatnonzero(transitions)+1):
                raise ValueError('Misaligned temporal links')
            starts = e['policy_window_start']
            if not np.array_equal(starts, np.arange(max(0, m-18))):
                raise ValueError('Invalid context3/future16 windows')
            e.update(record=r, policy_length=m)
            episodes.append(e)
        if (i+1) % 100 == 0:
            print(f'Cache integrity: {i+1}/{len(records)} episodes', flush=True)
    counts = {s: sum(r['split'] == s for r in records) for s in ('train', 'val', 'test')}
    if counts != manifest['splits']:
        raise ValueError('Manifest split counts differ')
    return episodes, dict(manifest_sha256=sha256(root/'manifest.json'),
                          config_sha256=manifest['config_sha256'],
                          checkpoint_sha256=CHECKPOINT_SHA, schema_sha256=SCHEMA_SHA,
                          split_episodes=counts, loaded_splits=list(splits),
                          episode_hashes_verified=len(records))


class Sequences:
    """Nonoverlapping supervised chunks, with causal history and masked tails.

    Every policy-domain observation is a target once per epoch. Prefix latents
    are past observations only; episode startup repeats its first observation.
    Labels never enter inputs. Object matching is shared across each chunk.
    """
    def __init__(self, episodes, split, length=8):
        self.episodes = [e for e in episodes if e['record']['split'] == split]
        if not self.episodes or length < 1:
            raise ValueError('Empty split or invalid sequence length')
        self.length, self.split = length, split
        self.items = [(i, start) for i, e in enumerate(self.episodes)
                      for start in range(0, e['policy_length'], length)]
        self.frames = sum(e['policy_length'] for e in self.episodes)

    def __len__(self):
        return len(self.items)

    def batch(self, indices, device):
        xs, ys, masks = [], [], []
        for idx in indices:
            i, start = self.items[int(idx)]
            e, t = self.episodes[i], self.length
            n = e['policy_length']
            # x[0:2] is history; x[2:] aligns with the t supervised outputs.
            xi = np.clip(np.arange(start-2, start+t), 0, n-1)
            yi = np.clip(np.arange(start, start+t), 0, n-1)
            xs.append(e['latents'][xi])
            ys.append(e['structured_targets'][yi])
            masks.append(np.arange(start, start+t) < n)
        return tuple(torch.as_tensor(np.stack(a), device=device) for a in (xs, ys, masks))


def fit_statistics(episodes):
    """Only training policy frames. Pool object classes to respect slot symmetry."""
    train = [e for e in episodes if e['record']['split'] == 'train']
    if not train:
        raise ValueError('No training episodes')
    z = np.concatenate([e['latents'][:e['policy_length']] for e in train]).astype(np.float64)
    y = np.concatenate([e['structured_targets'][:e['policy_length']] for e in train]).astype(np.float64)
    weights = np.ones(59, np.float32)
    prevalence = {}
    for name in BINARY_GROUPS:
        p = float(y[:, GROUPS[name]].mean())
        prevalence[name] = p
        weights[GROUPS[name]] = min(10., max(1., math.sqrt((1-p)/max(p, 1/len(y)))))
    # Constant comparator: training means in stored object slots; binary class
    # priors pooled over exchangeable slots. Evaluated with the same matcher.
    baseline = y.mean(0).astype(np.float32)
    for name in BINARY_GROUPS:
        p = np.clip(prevalence[name], 1e-5, 1-1e-5)
        baseline[GROUPS[name]] = np.log(p/(1-p))
    return dict(count=len(z), latent_mean=z.mean(0).tolist(),
                latent_std=np.maximum(z.std(0), .05).tolist(),
                positive_weights=weights.tolist(), binary_prevalence=prevalence,
                constant_baseline=baseline.tolist(),
                population='Training scenes, policy-domain observations only')


@dataclass
class Config:
    seed: int = 6280
    hidden: int = 256
    sequence: int = 8
    batch: int = 128
    epochs: int = 40
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 7
    max_hours: float = 2.0
    bf16: bool = True


class PhysicalReadout(nn.Module):
    """Three-frame causal MLP, under 250k trainable parameters at hidden=256.

    Output layout stays 59-D. Binary entries are weighted-training logits;
    calibrated_logits applies the analytic positive-weight prior correction.
    """
    def __init__(self, statistics, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.register_buffer('z_mean', torch.tensor(statistics['latent_mean'], dtype=torch.float32))
        self.register_buffer('z_std', torch.tensor(statistics['latent_std'], dtype=torch.float32))
        self.register_buffer('positive_weights', torch.tensor(statistics['positive_weights'], dtype=torch.float32))
        self.trunk = nn.Sequential(nn.Linear(576, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.cont_head, self.binary_head = nn.Linear(hidden, len(CONT)), nn.Linear(hidden, len(BINARY))

    def forward(self, latents):
        """(B,L,192) -> (B,L-2,59); outputs use only their last three frames."""
        if latents.ndim != 3 or latents.shape[1] < 3 or latents.shape[-1] != 192:
            raise ValueError('Expected at least three raw latent frames')
        z = (latents.float()-self.z_mean)/self.z_std
        # Current state plus finite differences, all in normalized latent units.
        x = torch.cat([z[:, 2:], z[:, 2:]-z[:, 1:-1], z[:, 1:-1]-z[:, :-2]], -1)
        h = self.trunk(x)
        out = torch.zeros(*h.shape[:-1], 59, device=h.device, dtype=torch.float32)
        out[..., CONT] = self.cont_head(h).float()
        out[..., BINARY] = self.binary_head(h).float()
        out[..., NONNEG] = F.softplus(out[..., NONNEG].clone())
        return out

    def calibrated_logits(self, output):
        out = output.clone()
        out[..., BINARY] -= self.positive_weights[BINARY].log()
        return out

    @torch.no_grad()
    def predict_sequence(self, latents, history=None):
        """Deployment helper: raw causal latents only; pad startup by repetition.

        `history` supplies up to two prior *real or imagined* latents. Retaining
        history across a candidate trajectory preserves motion information.
        Returns physical-scaled continuous entries and corrected binary logits.
        """
        if history is None or history.shape[1] == 0:
            prefix = latents[:, :1].expand(-1, 2, -1)
        else:
            prefix = history[:, -2:]
            if prefix.shape[1] == 1:
                prefix = prefix.expand(-1, 2, -1)
        return self.calibrated_logits(self(torch.cat([prefix, latents], 1)))


class Objective(nn.Module):
    def __init__(self, positive_weights):
        super().__init__()
        self.register_buffer('permutations', PERM_INDEX.clone())
        self.register_buffer('positive_weights', torch.as_tensor(positive_weights).float())
        # Equal mass to each of nine groups, then average inside each group.
        weights = torch.zeros(59)
        for ids in GROUPS.values():
            weights[ids] = 1/(len(GROUPS)*len(ids))
        self.register_buffer('group_weights', weights)

    @torch.no_grad()
    def align(self, pred, target, mask, geometry_only=False):
        """One of 24 joint permutations per sequence, never per-frame sorting.

        Evaluation uses geometry-only assignment to avoid choosing a slot
        permutation using the very contact labels whose accuracy we report.
        """
        candidates = target[:, :, self.permutations]  # B,T,24,59
        p = pred.detach().float()[:, :, None].expand_as(candidates)
        if geometry_only:
            ids = GROUPS['center']+GROUPS['extent']
            cost = (p[..., ids]-candidates[..., ids]).square().mean(-1)
        else:
            cost = self.element_loss(p, candidates).mul(self.group_weights).sum(-1)
        cost = (cost*mask[:, :, None]).sum(1)/mask.sum(1).clamp_min(1)[:, None]
        choice = cost.argmin(-1)
        batch = torch.arange(len(target), device=target.device)
        return candidates[batch, :, choice], choice

    def element_loss(self, pred, target):
        loss = torch.zeros_like(pred)
        loss[..., CONT] = F.smooth_l1_loss(pred[..., CONT], target[..., CONT], reduction='none', beta=.1)
        loss[..., BINARY] = F.binary_cross_entropy_with_logits(
            pred[..., BINARY], target[..., BINARY], pos_weight=self.positive_weights[BINARY], reduction='none')
        return loss

    def forward(self, pred, target, mask):
        aligned, _ = self.align(pred, target, mask)
        per_frame = (self.element_loss(pred.float(), aligned)*self.group_weights).sum(-1)
        return (per_frame*mask).sum()/mask.sum().clamp_min(1)


class Metrics:
    """Streaming physical-unit errors and calibrated binary metrics.

    Metrics are frame-weighted; independent generalization units are scenes,
    not the temporally correlated frames. Undefined precision/recall are null.
    """
    def __init__(self):
        self.frames = 0
        self.cont = {k: np.zeros(3) for k in CONTINUOUS_GROUPS}
        self.binary = {k: np.zeros(8) for k in BINARY_GROUPS}
        self.bins = {k: np.zeros((10, 3)) for k in BINARY_GROUPS}

    def update(self, pred, target, mask):
        p, y = pred.detach().float()[mask].cpu().numpy(), target.detach().float()[mask].cpu().numpy()
        self.frames += len(p)
        for name in CONTINUOUS_GROUPS:
            a, b = p[:, GROUPS[name]].astype(np.float64), y[:, GROUPS[name]].astype(np.float64)
            if name in ('hand', 'center', 'extent'):
                a, b = a*100, b*100  # 0.1 m scaled units -> millimetres
            elif name in ('linear_speed', 'angular_speed'):
                # Float64 exponentiation; never silently clip a numerical failure.
                scale = .02 if name == 'linear_speed' else .1
                a, b = np.expm1(a)*scale, np.expm1(b)*scale
            error = a-b
            if not np.isfinite(error).all():
                raise FloatingPointError(f'Nonfinite decoded {name}')
            self.cont[name] += [np.abs(error).sum(), np.square(error).sum(), error.size]
        for name in BINARY_GROUPS:
            logits, truth = p[:, GROUPS[name]], y[:, GROUPS[name]].astype(bool)
            # Stable sigmoid without overflow warnings.
            prob = np.exp(-np.logaddexp(0., -logits.astype(np.float64)))
            guessed = prob >= .5
            tp, fp, fn, tn = [(a & b).sum() for a, b in
                             [(guessed, truth), (guessed, ~truth), (~guessed, truth), (~guessed, ~truth)]]
            self.binary[name] += [tp, fp, fn, tn, np.square(prob-truth).sum(), prob.sum(), truth.sum(), truth.size]
            bins = np.minimum((prob*10).astype(int), 9).ravel()
            for j in range(10):
                take = bins == j
                self.bins[name][j] += [take.sum(), prob.ravel()[take].sum(), truth.ravel()[take].sum()]

    def report(self):
        out = dict(frames=self.frames, continuous={}, binary={})
        for name, (absolute, squared, n) in self.cont.items():
            unit = 'mm' if name in ('hand', 'center', 'extent') else ('m/s' if name == 'linear_speed' else 'rad/s')
            out['continuous'][name] = dict(mae=float(absolute/n) if n else None,
                                           rmse=float(math.sqrt(squared/n)) if n else None, unit=unit)
        for name, (tp, fp, fn, tn, brier, ps, ys, n) in self.binary.items():
            ece = sum(abs(s-y) for count, s, y in self.bins[name] if count)/max(n, 1)
            out['binary'][name] = dict(precision=float(tp/(tp+fp)) if tp+fp else None,
                recall=float(tp/(tp+fn)) if tp+fn else None,
                f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
                brier=float(brier/n) if n else None, ece_10_bins=float(ece),
                prevalence=float(ys/n) if n else None, mean_probability=float(ps/n) if n else None,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
        return out


def amp_context(device, enabled):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                          enabled=enabled and torch.device(device).type == 'cuda')


@torch.no_grad()
def evaluate(model, dataset, objective, device, batch=128, constant=None, bf16=False):
    model.eval()
    metrics, loss_sum, count = Metrics(), 0., 0
    for first in range(0, len(dataset), batch):
        x, y, mask = dataset.batch(range(first, min(first+batch, len(dataset))), device)
        if constant is None:
            with amp_context(device, bf16):
                raw = model(x)
            loss = objective(raw, y, mask)
            pred = model.calibrated_logits(raw)
        else:
            pred = torch.as_tensor(constant, dtype=torch.float32, device=device)[None, None].expand_as(y)
            weighted = pred.clone()
            weighted[..., BINARY] += objective.positive_weights[BINARY].log()
            loss = objective(weighted, y, mask)
        aligned, _ = objective.align(pred, y, mask, geometry_only=True)
        metrics.update(pred, aligned, mask)
        n = int(mask.sum())
        loss_sum += float(loss)*n
        count += n
    return dict(selection_loss=loss_sum/count, metrics=metrics.report(),
                matching='Geometry-only, shared joint permutation over each supervised chunk')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def train(episodes, provenance, out, config=None, device='cuda', resume=True):
    """Finite pilot, complete-epoch resume, best validation checkpoint, time cap.

    Latest carries optimizer/RNG state and the best weights; it is authoritative
    for resume. Histories are embedded in checkpoints so an interrupted JSON
    write cannot alter model selection. No test split is sampled or evaluated.
    """
    cfg = config or Config()
    if min(cfg.hidden, cfg.sequence, cfg.batch, cfg.epochs, cfg.patience) < 1 or cfg.max_hours <= 0:
        raise ValueError('Invalid training configuration')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime before training')
    use_bf16 = cfg.bf16 and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    seed_all(cfg.seed)
    stats = fit_statistics(episodes)
    train_data, val_data = (Sequences(episodes, s, cfg.sequence) for s in ('train', 'val'))
    if train_data.frames != stats['count']:
        raise ValueError('Statistics and training populations differ')
    model = PhysicalReadout(stats, cfg.hidden).to(device)
    objective = Objective(stats['positive_weights']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    contract = dict(config=asdict(cfg), provenance=provenance, statistics=stats,
                    code_sha256=sha256(__file__), effective_bf16=use_bf16,
                    finalization='Excluded from all readout training and validation',
                    target_schema=SCHEMA_ID, predictor='Frozen; not loaded for readout training')
    fingerprint = json_hash(contract)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    latest = out/'latest.pt'
    start_epoch, best, bad, elapsed_before, history = 0, math.inf, 0, 0., []
    best_state, best_epoch = None, 0
    rng = np.random.default_rng(cfg.seed)
    if latest.exists():
        if not resume:
            raise ValueError('Output already has a run; change RUN_NAME or enable resume')
        ckpt = torch.load(latest, map_location='cpu', weights_only=False)
        if ckpt['fingerprint'] != fingerprint:
            raise ValueError('Resume rejected: code/data/config/precision changed. Use a new run name.')
        model.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v) and k != 'step':
                    state[k] = v.to(device)
        start_epoch, best, bad = ckpt['epoch'], ckpt['best_loss'], ckpt['bad_epochs']
        elapsed_before, history = ckpt['elapsed_seconds'], ckpt['history']
        best_state, best_epoch = ckpt['best_state'], ckpt['best_epoch']
        rng.bit_generator.state = ckpt['numpy_rng']
        torch.set_rng_state(ckpt['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    elif any(out.iterdir()):
        # An interruption before the first epoch may leave only setup metadata.
        # Verify it and restart epoch one with the original seeded state.
        setup = out/'run-config.json'
        allowed = {'run-config.json', 'constant-baseline.json', 'run-config.json.tmp',
                   'constant-baseline.json.tmp', 'latest.pt.tmp'}
        if (not resume or not setup.exists()
                or json.loads(setup.read_text()).get('fingerprint') != fingerprint
                or not {p.name for p in out.iterdir()}.issubset(allowed)):
            raise ValueError('Nonempty output has no compatible checkpoint/setup; choose a new run name')
    atomic_json(out/'run-config.json', dict(contract=contract, fingerprint=fingerprint, environment=environment()))
    if not (out/'constant-baseline.json').exists():
        baseline = evaluate(model, val_data, objective, device, cfg.batch, stats['constant_baseline'])
        atomic_json(out/'constant-baseline.json', baseline)
    start_time = time.monotonic()
    steps_per_epoch = math.ceil(len(train_data)/cfg.batch)
    print(f'{sum(p.numel() for p in model.parameters()):,} trainable parameters; '
          f'{train_data.frames:,} train / {val_data.frames:,} validation frames; '
          f'{steps_per_epoch} steps/epoch; bf16={use_bf16}', flush=True)
    reason = 'epochs_complete'
    if bad >= cfg.patience:
        reason = 'early_stopping'
    elif elapsed_before >= cfg.max_hours*3600:
        reason = 'time_budget'
    else:
        for epoch in range(start_epoch, cfg.epochs):
            model.train()
            order = rng.permutation(len(train_data))
            total, frames, interrupted = 0., 0, False
            epoch_start = time.monotonic()
            for first in range(0, len(order), cfg.batch):
                if elapsed_before+time.monotonic()-start_time >= cfg.max_hours*3600:
                    interrupted = True
                    break
                x, y, mask = train_data.batch(order[first:first+cfg.batch], device)
                optimizer.zero_grad(set_to_none=True)
                with amp_context(device, use_bf16):
                    pred = model(x)
                loss = objective(pred, y, mask)  # matching and losses stay float32
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite training gradient')
                optimizer.step()
                n = int(mask.sum())
                total += float(loss.detach())*n
                frames += n
            if interrupted:
                # Do not checkpoint a partial epoch with a completed-epoch RNG.
                # latest.pt remains the preceding completed epoch; resume replays it.
                reason = 'time_budget_mid_epoch'
                break
            val = evaluate(model, val_data, objective, device, cfg.batch, bf16=use_bf16)
            improved = val['selection_loss'] < best-1e-6
            best, bad = (val['selection_loss'], 0) if improved else (best, bad+1)
            if improved:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch+1
            row = dict(epoch=epoch+1, training_loss=total/frames,
                       validation=val, seconds=time.monotonic()-epoch_start)
            history.append(row)
            elapsed = elapsed_before+time.monotonic()-start_time
            ckpt = dict(format='physical-readout-v1', state_dict=model.state_dict(),
                        optimizer=optimizer.state_dict(), epoch=epoch+1, best_loss=best,
                        bad_epochs=bad, elapsed_seconds=elapsed, history=history,
                        numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                        contract=contract, fingerprint=fingerprint,
                        best_state=best_state, best_epoch=best_epoch)
            # latest is the sole commit point; best export can always be rebuilt.
            atomic_save(latest, ckpt)
            export_best(out, ckpt)
            atomic_json(out/'history.json', history)
            print(f'Epoch {epoch+1}: train={total/frames:.5f} val={val["selection_loss"]:.5f} '
                  f'({row["seconds"]:.1f}s); best={best:.5f}', flush=True)
            if epoch == start_epoch:
                estimate = row['seconds']*(cfg.epochs-epoch-1)/60
                print(f'Measured estimate for remaining epochs: {estimate:.1f} minutes '
                      '(early stopping may finish sooner).', flush=True)
            if bad >= cfg.patience:
                reason = 'early_stopping'
                break
    if not latest.exists():
        raise RuntimeError('No full epoch completed within budget; reduce batch/sequence or revise budget')
    committed = torch.load(latest, map_location='cpu', weights_only=False)
    export_best(out, committed)
    atomic_json(out/'history.json', committed['history'])
    model.load_state_dict(committed['best_state'])
    summary = dict(status=reason, completed_epochs=committed['epoch'], best_epoch=committed['best_epoch'],
                   best_validation=committed['history'][committed['best_epoch']-1]['validation'],
                   elapsed_seconds=elapsed_before+time.monotonic()-start_time,
                   fingerprint=fingerprint, environment=environment(),
                   scope='Structured readout only; no predictor updates or stacking evaluation')
    atomic_json(out/'training-summary.json', summary)
    return model.eval(), summary


def export_best(out, committed):
    """Inference-only best checkpoint, recoverable from the latest commit."""
    keep = ['format', 'contract', 'fingerprint']
    value = {k: committed[k] for k in keep}
    value.update(state_dict=committed['best_state'], epoch=committed['best_epoch'],
                 validation=committed['history'][committed['best_epoch']-1]['validation'])
    atomic_save(Path(out)/'best.pt', value)


def load_readout(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    contract = ckpt['contract']
    if ckpt['format'] != 'physical-readout-v1' or contract['target_schema'] != SCHEMA_ID:
        raise ValueError('Unsupported readout checkpoint')
    model = PhysicalReadout(contract['statistics'], contract['config']['hidden']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt


@torch.no_grad()
def imagined_diagnostic(readout, world_model, episodes, out, windows_per_scene=4, batch=32, bf16=False):
    """Validation demonstration actions, h1/4/16 transfer; NOT candidate labels.

    Use one geometry-derived permutation over all 16 future frames per window.
    Each scene contributes evenly spaced recorded windows; no new simulator
    collection and no training on imagined validation trajectories.
    """
    device = next(readout.parameters()).device
    world_model.eval().requires_grad_(False)
    readout.eval()
    objective = Objective(readout.positive_weights).to(device)
    jobs = []
    for e in episodes:
        if e['record']['split'] != 'val':
            continue
        starts = e['policy_window_start']
        if len(starts):
            ids = np.unique(np.linspace(0, len(starts)-1, min(windows_per_scene, len(starts))).astype(int))
            jobs.extend((e, int(starts[i])) for i in ids)
    if not jobs or windows_per_scene < 1:
        raise ValueError('No diagnostic validation windows')
    streams = {mode: {h: Metrics() for h in (1, 4, 16)} for mode in ('real_latents', 'imagined_latents')}
    latent_errors = {h: [0., 0] for h in (1, 4, 16)}
    before = state_digest(world_model)
    for first in range(0, len(jobs), batch):
        selected = jobs[first:first+batch]
        z = torch.as_tensor(np.stack([e['latents'][s:s+19] for e, s in selected]), device=device)
        a = torch.as_tensor(np.stack([e['actions_normalized'][s:s+18] for e, s in selected]), device=device)
        y = torch.as_tensor(np.stack([e['structured_targets'][s+3:s+19] for e, s in selected]), device=device)
        with amp_context(device, bf16):
            future = world_model.rollout(z[:, :3], world_model.action_encoder(a), 16).float()
            raw_real = readout(z)[:, 1:]  # z[3]..z[18], each with two causal predecessors
            raw_imagined = readout(torch.cat([z[:, :3], future], 1))[:, 1:]
        mask = torch.ones(y.shape[:2], dtype=torch.bool, device=device)
        for mode, raw in [('real_latents', raw_real), ('imagined_latents', raw_imagined)]:
            pred = readout.calibrated_logits(raw)
            aligned, _ = objective.align(pred, y, mask, geometry_only=True)
            for h in (1, 4, 16):
                streams[mode][h].update(pred[:, h-1:h], aligned[:, h-1:h], mask[:, :1])
        for h in (1, 4, 16):
            error = (future[:, h-1]-z[:, h+2]).square()
            latent_errors[h][0] += float(error.sum())
            latent_errors[h][1] += error.numel()
    after = state_digest(world_model)
    if before != after:
        raise RuntimeError('Frozen world model changed during diagnostic')
    report = dict(scope='Open-loop demonstration-action validation, not policy-candidate ranking or official evaluation',
                  windows=len(jobs), scenes=len({e['record']['scene_seed'] for e, _ in jobs}),
                  windows_per_scene=windows_per_scene, horizons_blocks=[1, 4, 16], block_seconds=.5,
                  world_model_unchanged=before == after,
                  world_model_state_sha256=after,
                  latent_mse={str(h): s/n for h, (s, n) in latent_errors.items()},
                  metrics={mode: {str(h): m.report() for h, m in hs.items()} for mode, hs in streams.items()},
                  matching='Geometry-only joint assignment shared across all 16 future steps')
    atomic_json(out, report)
    return report


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

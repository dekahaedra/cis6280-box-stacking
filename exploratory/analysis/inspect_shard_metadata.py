"""Audit raw-shard metadata using only the standard library; archive is read-only.

This checks metadata and record consistency, not NPZ payloads or physical replay.
Run from any directory with --shard and optionally --out.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stats(values):
    values = sorted(values)
    if not values:
        return None
    def percentile(q):
        p = (len(values) - 1) * q
        lo, hi = math.floor(p), math.ceil(p)
        return values[lo] + (values[hi] - values[lo]) * (p - lo)
    return dict(n=len(values), min=values[0], p25=percentile(.25),
                median=statistics.median(values), mean=statistics.mean(values),
                p75=percentile(.75), max=values[-1])


def scene_split(seed):
    bucket = int(hashlib.sha256(f'stacking-split-v1/{int(seed)}'.encode()).hexdigest(), 16) % 100
    return 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'


def noise_bin(sigma):
    if sigma == 0:
        return 'zero'
    for ceiling in (.01, .04, .1, .2):
        if sigma <= ceiling:
            return f'positive_sigma<={ceiling}'
    return 'sigma>0.2'


def group_summary(rows):
    return dict(episodes=len(rows), splits=dict(Counter(r['split'] for r in rows)),
                outcomes=dict(Counter(r['outcome_class'] for r in rows)),
                success_count=sum(r['success'] for r in rows),
                final_stable_height_m=stats([r['final_height_m'] for r in rows]),
                final_scored_count_hist=dict(Counter(r['final_count'] for r in rows)),
                control_steps=stats([r['control_steps'] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('outputs/data-inspection'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    entries = defaultdict(dict)
    total_files, total_bytes = 0, 0
    with tarfile.open(args.shard, 'r:') as archive:
        for member in archive:
            if not member.isfile():
                continue
            total_files += 1
            total_bytes += member.size
            parent, filename = member.name.rsplit('/', 1)
            entry = entries[parent]
            if filename in entry:
                raise ValueError(f'Duplicate archive member: {member.name}')
            entry[filename] = {'size': member.size}
            if filename in ('metadata.json', 'record.json'):
                raw = archive.extractfile(member).read()
                entry[filename].update(data=json.loads(raw), sha256=hashlib.sha256(raw).hexdigest())
                if filename == 'metadata.json' and sum('metadata.json' in e for e in entries.values()) % 100 == 0:
                    print(f'Read {sum("metadata.json" in e for e in entries.values())} episode metadata files', flush=True)

    rows, issues, constants, examples = [], [], defaultdict(Counter), {}
    material_counts, size_counts, inventories = Counter(), Counter(), Counter()
    stages = defaultdict(list)
    episode_ids, seed_splits = Counter(), defaultdict(set)
    event_names = ('grasp_attempt', 'lift', 'grasp_failure', 'placement', 'drop', 'collapse', 'ground_fall', 'regrasp')
    constants_keys = ('schema', 'source', 'condition', 'resolution', 'rgb_every', 'action_dt',
                      'physics_dt', 'time_limit', 'camera_names', 'joint_names', 'action_scale',
                      'actuator_limits', 'mujoco', 'labeler_version', 'integration_state_spec',
                      'stages', 'shaping_terms', 'material_catalog', 'policy', 'start', 'source_sha256')
    metadata_checksum_verified = 0
    for parent, entry in sorted(entries.items()):
        missing = sorted(set(('metadata.json', 'record.json', 'observations.npz', 'privileged.npz', 'preview.mp4')) - entry.keys())
        if missing:
            issues.append(dict(episode=parent, check='missing_files', details=missing))
        if 'metadata.json' not in entry or 'record.json' not in entry:
            continue
        m, r = entry['metadata.json']['data'], entry['record.json']['data']
        eid = m['episode_id']
        def check(condition, name):
            if not condition:
                issues.append(dict(episode=eid, check=name))
        check(Path(parent).name == eid, 'directory_episode_id')
        for key in ('episode_id', 'scene_seed', 'split', 'success', 'execution_status', 'outcome_class', 'control_steps', 'outcome', 'summary'):
            check(m.get(key) == r.get(key), 'metadata_record_' + key)
        check(m['split'] == scene_split(m['scene_seed']), 'deterministic_scene_split')
        check(m['scene']['seed'] == m['scene_seed'], 'scene_seed_consistency')
        check(r['sha256']['metadata'] == entry['metadata.json']['sha256'], 'metadata_checksum')
        metadata_checksum_verified += r['sha256']['metadata'] == entry['metadata.json']['sha256']
        for key, size in r['bytes'].items():
            filename = Path(r[key]).name
            check(filename in entry and entry[filename]['size'] == size, 'recorded_file_size_' + key)
        n, control = r['transitions'], m['control_steps']
        check(0 < control <= n, 'control_transition_lengths')
        check(abs(m['outcome']['elapsed_seconds'] - control*m['action_dt']) < 1e-6, 'control_elapsed_time')
        check(abs(m['outcome']['finalization_seconds'] - (n-control)*m['action_dt']) < 1e-6, 'finalization_time')
        check(len(m['joint_names']) == len(m['action_scale']) == len(m['actuator_limits']) == 25, 'action_joint_dimensions')
        objects = m['scene']['objects']
        check(len(objects) == 4, 'object_count')
        check(sorted(round(o['size'][2]*1000) for o in objects) == [55,55,85,85], 'height_inventory')
        check(all(o['size'][0] == o['size'][1] and round(o['size'][0]*1000) in (50,55,60) for o in objects), 'square_footprints')
        check(all(o['yaw'] == 0 for o in objects), 'initial_yaw_zero')
        check(all(o['material'] in m['material_catalog'] for o in objects), 'material_definitions')
        o, summary = m['outcome'], m['summary']
        full = o['scored_object_count'] == 4 and o['final_stable_height_m'] >= .95*sum(obj['size'][2] for obj in objects)
        check(bool(m['success']) == full, 'full_stack_success_criterion')
        expected_class = 'execution_error' if m['execution_status'] != 'ok' else 'full_stack' if full else 'partial_stack' if o['final_stable_height_m'] > 0 else 'no_stable_height'
        check(m['outcome_class'] == expected_class, 'outcome_class_criterion')
        check(summary['scored_object_count'] == o['scored_object_count'] and summary['final_stable_height_m'] == o['final_stable_height_m'], 'summary_final_outcome')
        check(abs(sum(summary['stage_fraction'].values())-1) < 1e-6, 'stage_fractions_sum')
        event_counts = Counter(e['event'] for e in m['events'])
        check(all(event_counts[k] == summary['event_counts'][k] for k in event_names), 'event_summary_counts')
        check(all(0 <= e['step'] <= n and 0 <= e['object'] < 4 for e in m['events']), 'event_indices')
        sigma = m['noise']['sampled_sigma']
        check(sigma == 0 or .005 <= sigma <= .2, 'noise_sigma_range')
        episode_ids[eid] += 1
        seed_splits[m['scene_seed']].add(m['split'])
        for key in constants_keys:
            constants[key][json.dumps(m.get(key), sort_keys=True)] += 1
        material_counts.update(obj['material'] for obj in objects)
        size_counts.update('x'.join(str(round(x*1000)) for x in obj['size']) for obj in objects)
        inventories[json.dumps(sorted(obj['material'] for obj in objects))] += 1
        for name, fraction in summary['stage_fraction'].items():
            stages[name].append((fraction, n+1))
        during = Counter(e['event'] for e in m['events'] if e['step'] <= control)
        after = Counter(e['event'] for e in m['events'] if e['step'] > control)
        row = dict(episode_id=eid, scene_seed=m['scene_seed'], split=m['split'],
                   success=m['success'], execution_status=m['execution_status'], outcome_class=m['outcome_class'],
                   sigma=sigma, noise_bin=noise_bin(sigma), control_steps=control, transitions=n,
                   finalization_steps=n-control, final_height_m=o['final_stable_height_m'], final_count=o['scored_object_count'],
                   max_instant_height_m=summary['max_instant_height_m'],
                   max_instant_structure_count=summary['max_instant_structure_count'],
                   stop_reason=o['stop_reason'], park_reached=o.get('park_reached'),
                   recovered=summary['recovered'], failure_types=summary['failure_types'],
                   event_counts=dict(event_counts), events_at_or_before_control_end=dict(during),
                   events_after_control_end=dict(after), stage_fraction=summary['stage_fraction'],
                   whole_agent_action_blocks=control//5, structured_image_samples_through_control_end=control//m['rgb_every']+1,
                   sampled_rgb_frames_including_finalization=n//m['rgb_every']+1+int(n % m['rgb_every'] != 0),
                   joint_order_fingerprint=fingerprint(m['joint_names']), scene_fingerprint=fingerprint(m['scene']),
                   material_inventory=sorted(obj['material'] for obj in objects))
        rows.append(row)
        examples.setdefault(m['outcome_class'], eid)
    check_counts = Counter(issue['check'] for issue in issues)
    noise_groups, split_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        noise_groups[row['noise_bin']].append(row)
        split_groups[row['split']].append(row)
    consistent = {k:json.loads(next(iter(c))) for k,c in constants.items() if len(c) == 1}
    variable = {k:[dict(value=json.loads(v), episodes=count) for v,count in c.items()] for k,c in constants.items() if len(c) > 1}
    event_report = {}
    for event in event_names:
        event_report[event] = dict(episodes=sum(r['event_counts'].get(event,0)>0 for r in rows),
            total=sum(r['event_counts'].get(event,0) for r in rows),
            episodes_with_event_at_or_before_control_end=sum(r['events_at_or_before_control_end'].get(event,0)>0 for r in rows),
            events_after_control_end=sum(r['events_after_control_end'].get(event,0) for r in rows))
    report = dict(
        shard=str(args.shard.resolve()), archive_size_bytes=args.shard.stat().st_size,
        scope='All metadata.json and record.json files plus TAR member presence/sizes. No NPZ payload validation, archive-wide payload checksum, or physical replay in this audit.',
        inventory=dict(episode_directories=len(entries), files=total_files, payload_bytes=total_bytes, parsed_episodes=len(rows)),
        integrity=dict(metadata_checksums_verified=metadata_checksum_verified, issues_by_check=dict(check_counts), issues=issues,
                       duplicate_episode_ids=[e for e,n in episode_ids.items() if n>1],
                       scenes_with_multiple_splits=[s for s,v in seed_splits.items() if len(v)>1]),
        scenes=dict(unique_seeds=len(seed_splits), min_seed=min(seed_splits), max_seed=max(seed_splits)),
        overall=group_summary(rows), by_split={s:group_summary(v) for s,v in sorted(split_groups.items())},
        by_noise_bin={s:group_summary(v) for s,v in sorted(noise_groups.items())},
        consistent_metadata=consistent, variable_metadata=variable,
        boundaries=dict(control_steps=stats([r['control_steps'] for r in rows]),
            finalization_steps=stats([r['finalization_steps'] for r in rows]),
            total_policy_control_steps=sum(r['control_steps'] for r in rows),
            total_finalization_steps=sum(r['finalization_steps'] for r in rows),
            whole_agent_action_blocks=sum(r['whole_agent_action_blocks'] for r in rows),
            image_samples_through_control_end=sum(r['structured_image_samples_through_control_end'] for r in rows),
            policy_control_ends_off_five_step_grid=sum(r['control_steps']%5 != 0 for r in rows),
            stop_reasons=dict(Counter(r['stop_reason'] for r in rows))),
        events=event_report,
        stage_fractions=dict(whole_episode_observation_weighted={k:sum(f*n for f,n in v)/sum(n for _,n in v) for k,v in stages.items()},
            note='Includes automatic finalization; policy-only fractions require per-step arrays.'),
        scene_objects=dict(material_object_counts=dict(material_counts), dimensions_mm_counts=dict(size_counts), material_inventories=dict(inventories)),
        progress=dict(max_instant_structure_count_hist=dict(Counter(r['max_instant_structure_count'] for r in rows)),
            note='Metadata max_instant_structure_count can sum separate goal-zone structures; it is NOT the benchmark peak connected tower count.'),
        examples_by_outcome=examples,
    )
    (args.out/'first-shard-metadata-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'first-shard-episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({k:report[k] for k in ('inventory','integrity','scenes','overall','by_split','by_noise_bin','boundaries','events','stage_fractions','examples_by_outcome')},indent=2))
    print('Variable configuration fields:',list(variable))
    print('Reports saved in', args.out)
    return bool(issues)


if __name__ == '__main__':
    raise SystemExit(main())

"""Check physical-readout-v1 labels on representative training episodes.

Standard library only. Read TAR/NPZ files without extracting images or loading a
model. This is a schema audit, not the production cache or a learned-model test.
"""
import argparse
import os
import array
import ast
from collections import Counter
import io
import itertools
import json
import math
from pathlib import Path
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT/'structured-feature-schema.json').read_text())
PAIRS = [tuple(p) for p in SCHEMA['layout'][2]['pair_order']]
POSITION_SCALE = SCHEMA['scales']['position_m']
SPEED_SCALE = SCHEMA['scales']['linear_speed_m_per_s']
ANGULAR_SCALE = SCHEMA['scales']['angular_speed_rad_per_s']


def read_array(archive, name):
    with archive.open(name+'.npy') as stream:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError('Invalid NPY magic')
        version = tuple(stream.read(2))
        size = 2 if version == (1, 0) else 4
        length = int.from_bytes(stream.read(size), 'little')
        header = ast.literal_eval(stream.read(length).decode('utf8' if version[0] >= 3 else 'latin1').strip())
        if header['fortran_order']:
            raise ValueError('Expected C-order arrays')
        dtype = header['descr']
        result = array.array({'f4':'f','f8':'d','i4':'i','i2':'h','b1':'B'}[dtype[1:]])
        result.frombytes(stream.read())
        if dtype[0] in '<>' and ((dtype[0] == '<') != (sys.byteorder == 'little')):
            result.byteswap()
        assert len(result) == math.prod(header['shape'])
        return result, tuple(header['shape'])


def vector_at(data, t, origin):
    point = data['hand_point'][3*t:3*t+3]
    vector = [(point[k]-origin[k])/POSITION_SCALE for k in range(3)]
    for i in range(4):
        bounds = data['object_bounds'][t*24+i*6:t*24+i*6+6]
        velocity = data['object_velocity'][t*24+i*6:t*24+i*6+6]
        vector.extend(((bounds[k]+bounds[k+3])/2-origin[k])/POSITION_SCALE for k in range(3))
        vector.extend((bounds[k+3]-bounds[k])/(2*POSITION_SCALE) for k in range(3))
        vector.extend((math.log1p(math.sqrt(sum(v*v for v in velocity[3:]))/SPEED_SCALE),
                       math.log1p(math.sqrt(sum(v*v for v in velocity[:3]))/ANGULAR_SCALE)))
        vector.extend(float(data[field][t*4+i] > 0) for field in (
            'object_table_support','object_hand_contacts','object_ground_contacts'))
    vector.extend(float(data['object_support'][t*16+i*4+j] > 0) for i,j in PAIRS)
    return vector


def connected_count_height(bounds, table, hand, ground, support, goal, half):
    """Task tower convention: free nodes reachable from in-zone table roots.

    Deliberately applies zone bounds to roots, matching signals.structure(),
    rather than adding a stricter requirement for every upper object.
    """
    free = [not (hand[i] or ground[i]) for i in range(4)]
    rooted = {i for i in range(4) if table[i] and free[i] and all(
        bounds[i][k] >= goal[k]-half and bounds[i][k+3] <= goal[k]+half for k in range(2))}
    todo = list(rooted)
    while todo:
        i = todo.pop()
        for j in range(4):
            if support[i][j] and free[j] and j not in rooted:
                rooted.add(j)
                todo.append(j)
    best = (0, 0.)
    seen = set()
    for start in sorted(rooted):
        if start in seen:
            continue
        component, todo = {start}, [start]
        while todo:
            i = todo.pop()
            for j in rooted-component:
                if support[i][j] or support[j][i]:
                    component.add(j)
                    todo.append(j)
        seen.update(component)
        best = max(best, (len(component), max(bounds[i][5] for i in component)))
    return best


def decoded_state(vector, origin):
    bounds, table, hand, ground = [], [], [], []
    for i in range(4):
        start = 3+11*i
        center = [vector[start+k]*POSITION_SCALE+origin[k] for k in range(3)]
        extent = [vector[start+3+k]*POSITION_SCALE for k in range(3)]
        bounds.append([center[k]-extent[k] for k in range(3)]+[center[k]+extent[k] for k in range(3)])
        table.append(vector[start+8] > .5)
        hand.append(vector[start+9] > .5)
        ground.append(vector[start+10] > .5)
    support = [[False]*4 for _ in range(4)]
    for value,(i,j) in zip(vector[47:], PAIRS):
        support[i][j] = value > .5
    return bounds, table, hand, ground, support


def permute(vector, permutation):
    result = vector[:3]
    for old in permutation:
        result.extend(vector[3+old*11:3+(old+1)*11])
    pair_index = {pair:k for k,pair in enumerate(PAIRS)}
    result.extend(vector[47+pair_index[permutation[i],permutation[j]]] for i,j in PAIRS)
    return result


def synthetic_checks():
    def make(count=4):
        bounds = [[-.07+i*.035,-.015,0.,-.04+i*.035,.015,.03] for i in range(count)]
        return bounds, [True]*4, [False]*4, [False]*4, [[False]*4 for _ in range(4)]
    state = make()
    assert connected_count_height(*state,[0,0],.085)[0] == 1
    bounds,table,hand,ground,support = state
    bounds[1] = [bounds[0][0],-.015,.03,bounds[0][3],.015,.06]
    table[1] = False
    support[0][1] = True
    assert connected_count_height(*state,[0,0],.085) == (2,.06)
    hand[1] = True
    assert connected_count_height(*state,[0,0],.085)[0] == 1
    hand[1] = False
    support[0][1] = False
    assert connected_count_height(*state,[0,0],.085)[0] == 1
    support[0][1] = True
    ground[0] = True
    assert connected_count_height(*state,[0,0],.085)[0] == 1
    return ['separate_boxes_count_as_one','supported_stack_counts_as_two',
            'held_top_excluded','unsupported_top_excluded','invalid_base_cannot_support_top']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'audits/data-inspection/feature-schema-validation.json')
    args = parser.parse_args()
    rows = [json.loads(line) for line in (Path(os.environ.get('CIS6280_DATA_ROOT', str(ROOT/'data'))).expanduser()/'audits/data-inspection/first-shard-episodes.jsonl').read_text().splitlines()]
    criteria = {
        'full_stack':lambda r:r['outcome_class']=='full_stack',
        'partial_stack':lambda r:r['outcome_class']=='partial_stack',
        'no_stable_height':lambda r:r['outcome_class']=='no_stable_height',
        'collapse':lambda r:r['events_at_or_before_control_end'].get('collapse',0)>0,
        'ground_fall':lambda r:r['events_at_or_before_control_end'].get('ground_fall',0)>0,
        'zero_noise':lambda r:r['sigma']==0,
        'high_noise':lambda r:r['sigma']>.1,
        'off_grid_end':lambda r:r['control_steps']%5!=0,
    }
    selection = {name:next(r['episode_id'] for r in rows if r['split']=='train' and predicate(r)) for name,predicate in criteria.items()}
    wanted = set(selection.values())
    contents = {eid:{} for eid in wanted}
    for eid in sorted(wanted):
        print('Selected training episode:',eid,flush=True)
    with tarfile.open(args.shard,'r:') as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts = member.name.split('/')
            if len(parts)<3 or parts[-2] not in wanted or parts[-1] not in ('metadata.json','observations.npz','privileged.npz'):
                continue
            contents[parts[-2]][parts[-1]] = archive.extractfile(member).read()
            if all(len(files)==3 for files in contents.values()):
                break
    results = []
    bool_indices = [3+11*i+k for i in range(4) for k in (8,9,10)]+list(range(47,59))
    assert len(bool_indices)==24 and SCHEMA['structured_dimensions']==59
    for eid,files in sorted(contents.items()):
        meta = json.loads(files['metadata.json'])
        assert meta['split']=='train'
        goal = [meta['scene']['goal_x'],meta['scene']['goal_y']]
        assert goal == SCHEMA['frame']['assignment_goal_xy_m']
        half = meta['scene']['goal_half_width']
        assert half == SCHEMA['frame']['assignment_goal_half_width_m']
        origin = goal+[SCHEMA['frame']['table_surface_z_m']]
        with zipfile.ZipFile(io.BytesIO(files['privileged.npz'])) as archive:
            data,shapes = {},{}
            for field in ('hand_point','object_bounds','object_velocity','object_table_support',
                          'object_hand_contacts','object_ground_contacts','object_support'):
                data[field],shapes[field] = read_array(archive,field)
        with zipfile.ZipFile(io.BytesIO(files['observations.npz'])) as archive:
            rgb_steps,_ = read_array(archive,'rgb_steps')
            mask,_ = read_array(archive,'agent_action_mask')
        n = shapes['hand_point'][0]
        assert shapes == {'hand_point':(n,3),'object_bounds':(n,4,2,3),
                          'object_velocity':(n,4,6),'object_table_support':(n,4),
                          'object_hand_contacts':(n,4),'object_ground_contacts':(n,4),
                          'object_support':(n,4,4)}
        assert len(mask)==n-1 and sum(mask)==meta['control_steps']
        histogram,positive = Counter(),Counter()
        max_error = 0.
        min_value,max_value = float('inf'),-float('inf')
        last_vector = None
        for t in range(n):
            vector = vector_at(data,t,origin)
            assert len(vector)==59 and all(math.isfinite(x) for x in vector)
            assert all(vector[k] in (0.,1.) for k in bool_indices)
            assert all(vector[3+11*i+k]>=0 for i in range(4) for k in (3,4,5,6,7))
            decoded = decoded_state(vector,origin)
            raw_bounds = [list(data['object_bounds'][t*24+i*6:t*24+(i+1)*6]) for i in range(4)]
            raw_flags = [[bool(data[field][t*4+i]) for i in range(4)] for field in (
                'object_table_support','object_hand_contacts','object_ground_contacts')]
            raw_support = [[bool(data['object_support'][t*16+i*4+j]) for j in range(4)] for i in range(4)]
            assert all(not raw_support[i][i] for i in range(4))
            reference = connected_count_height(raw_bounds,*raw_flags,raw_support,goal,half)
            reconstructed = connected_count_height(*decoded,goal,half)
            assert reference[0] == reconstructed[0]
            max_error = max(max_error,abs(reference[1]-reconstructed[1]))
            assert abs(reference[1]-reconstructed[1]) < 1e-12
            for i in range(4):
                raw_v = data['object_velocity'][t*24+i*6:t*24+i*6+6]
                for offset,values,scale in ((6,raw_v[3:],SPEED_SCALE),(7,raw_v[:3],ANGULAR_SCALE)):
                    actual = math.sqrt(sum(x*x for x in values))
                    recovered = math.expm1(vector[3+11*i+offset])*scale
                    assert math.isclose(actual,recovered,rel_tol=1e-12,abs_tol=1e-12)
            if t<=meta['control_steps']:
                histogram[reference[0]] += 1
                for key,flag in zip(('table_support','hand_contact','ground_contact'),raw_flags):
                    positive[key] += sum(flag)
                positive['directed_box_support'] += sum(sum(row) for row in raw_support)
            min_value = min(min_value,min(vector))
            max_value = max(max_value,max(vector))
            last_vector = vector
        # Check all object permutations on a real snapshot; test another snapshot
        # with the maximum number of support edges to cover nontrivial graphs.
        best_t = max(range(n),key=lambda t:sum(data['object_support'][t*16:(t+1)*16]))
        for vector in (last_vector,vector_at(data,best_t,origin)):
            expected = connected_count_height(*decoded_state(vector,origin),goal,half)
            for permutation in itertools.permutations(range(4)):
                actual = connected_count_height(*decoded_state(permute(vector,permutation),origin),goal,half)
                assert actual[0]==expected[0] and abs(actual[1]-expected[1])<1e-12
        results.append(dict(episode_id=eid,split=meta['split'],numeric_observations=n,
            rgb_observations_through_control_end=sum(t<=meta['control_steps'] for t in rgb_steps),
            control_steps=meta['control_steps'],tower_count_histogram_through_control_end=dict(histogram),
            positive_labels_through_control_end=dict(positive),
            max_reconstructed_height_error_m=max_error,encoded_value_range=[min_value,max_value],
            note='Scalar inventory at 10 Hz includes finalization for extraction checks; training-domain counts above end at policy control.'))
        print('Validated',eid,n,'numeric observations',flush=True)
    report = dict(schema_id=SCHEMA['schema_id'],structured_dimensions=59,
        synthetic_checks=synthetic_checks(),selection=selection,episodes=results,
        total_numeric_observations=sum(r['numeric_observations'] for r in results),
        total_rgb_observations_through_control_end=sum(r['rgb_observations_through_control_end'] for r in results),
        passed=True,
        checks=['required fields and shapes','finite 59-D extraction','binary target validity',
                'nonnegative extents and speed targets','lossless speed-transform round trip',
                'instantaneous task-convention connected count and height preserved by encoding',
                'score invariance under all 24 joint object/graph permutations on two snapshots per episode'],
        limitations=['Six selected training episodes, not all 500 episodes or all shards.',
                     'Count/height comparison uses a standard-library transcription of the task convention, not an imported NumPy task function.',
                     'Does not test model observability, prediction accuracy, stability certification, or closed-loop improvement.',
                     'No frozen-encoder inference or training cache was built.'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('structured_dimensions','total_numeric_observations','total_rgb_observations_through_control_end','passed')},indent=2))


if __name__ == '__main__':
    main()

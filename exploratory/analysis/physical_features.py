"""Vectorized extraction of the agreed physical-readout-v1 supervision.

This module consumes training ground truth, never evaluation observations.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / 'structured-feature-schema.json'
SCHEMA = json.loads(SCHEMA_PATH.read_text())
PAIRS = np.asarray(SCHEMA['layout'][2]['pair_order'], dtype=np.int64)
BINARY_INDICES = np.asarray([3 + 11*i + k for i in range(4) for k in (8, 9, 10)] + list(range(47, 59)))
CONTINUOUS_INDICES = np.asarray([i for i in range(59) if i not in set(BINARY_INDICES)])
REQUIRED_FIELDS = ('hand_point', 'object_bounds', 'object_velocity',
                   'object_table_support', 'object_hand_contacts',
                   'object_ground_contacts', 'object_support')


def structured_targets(privileged, steps, metadata):
    """Return float32 (N,59), aligned to the specified raw observation indices."""
    if SCHEMA['schema_id'] != 'cis6280-physical-readout-v1':
        raise ValueError('Extractor supports only physical-readout-v1')
    goal = [metadata['scene']['goal_x'], metadata['scene']['goal_y']]
    if goal != SCHEMA['frame']['assignment_goal_xy_m'] or metadata['scene']['goal_half_width'] != SCHEMA['frame']['assignment_goal_half_width_m']:
        raise ValueError('Task geometry differs from the fixed observation contract')
    steps = np.asarray(steps, dtype=np.int64)
    if steps.ndim != 1 or steps.size == 0:
        raise ValueError('Expected a nonempty vector of observation indices')
    total = privileged['hand_point'].shape[0]
    expected_shapes = {'hand_point': (total,3), 'object_bounds': (total,4,2,3),
                       'object_velocity': (total,4,6), 'object_table_support': (total,4),
                       'object_hand_contacts': (total,4), 'object_ground_contacts': (total,4),
                       'object_support': (total,4,4)}
    if any(privileged[k].shape != shape for k, shape in expected_shapes.items()):
        raise ValueError('Unexpected structured-state array shapes')
    if steps.min() < 0 or steps.max() >= total:
        raise ValueError('Observation index out of range')
    origin = np.asarray(goal + [SCHEMA['frame']['table_surface_z_m']], dtype=np.float64)
    scale = SCHEMA['scales']['position_m']
    bounds = privileged['object_bounds'][steps].astype(np.float64)
    velocity = privileged['object_velocity'][steps].astype(np.float64)
    objects = np.concatenate([
        (bounds.mean(axis=2) - origin) / scale,
        (bounds[:,:,1] - bounds[:,:,0]) / (2*scale),
        np.log1p(np.linalg.norm(velocity[:,:,3:], axis=-1, keepdims=True) / SCHEMA['scales']['linear_speed_m_per_s']),
        np.log1p(np.linalg.norm(velocity[:,:,:3], axis=-1, keepdims=True) / SCHEMA['scales']['angular_speed_rad_per_s']),
        (privileged['object_table_support'][steps] > 0)[...,None],
        (privileged['object_hand_contacts'][steps] > 0)[...,None],
        (privileged['object_ground_contacts'][steps] > 0)[...,None],
    ], axis=-1)
    support = privileged['object_support'][steps]
    if np.diagonal(support, axis1=1, axis2=2).any():
        raise ValueError('Support graph has a nonzero diagonal')
    result = np.concatenate([
        (privileged['hand_point'][steps] - origin) / scale,
        objects.reshape(len(steps), 44),
        (support[:,PAIRS[:,0],PAIRS[:,1]] > 0).astype(np.float64),
    ], axis=1).astype(np.float32)
    if result.shape != (len(steps),59) or not np.isfinite(result).all():
        raise ValueError('Invalid structured targets')
    if not np.isin(result[:,BINARY_INDICES], (0,1)).all():
        raise ValueError('Non-binary classification targets')
    return result

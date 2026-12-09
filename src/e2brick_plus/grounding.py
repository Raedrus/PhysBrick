"""Observed-assembly root proposals; every internal relative pose is preserved."""
from dataclasses import replace
from itertools import permutations, product

import numpy as np


def cube_rotations():
    result = []
    for permutation in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, permutation]*np.asarray(signs)
            if np.linalg.det(rotation) > .5:
                result.append(rotation)
    return sorted(result, key=lambda r: (not np.array_equal(r, np.eye(3)), tuple(r.flatten())))


def root_candidate(graph, rotation, resources):
    from bricknet.data import load_catalog
    from .decisions import seat_once
    from .physics_bricknet import collider_geometry
    rotation = np.asarray(rotation)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T@rotation, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('proper rigid rotation required')
    transform = np.eye(4)
    transform[:3, :3] = rotation
    candidate, _ = seat_once(replace(graph, transforms=transform@graph.transforms), resources)
    catalog = load_catalog()
    points = []
    for pid, matrix in zip(candidate.part_ids, candidate.transforms):
        vertices, _ = collider_geometry(str(resources/'cvx'/(catalog.id_to_stem[pid]+'.cvx.obj')))
        points.append(vertices@matrix[:3, :3].T+matrix[:3, 3])
    points = np.concatenate(points)
    return candidate, float(np.ptp(points[:, 1]))


def choose_grounding(rows):
    accepted = [r for r in rows if r['receipt']['status'] == 'PASS']
    return min(accepted, key=lambda r: (r['height_ldu'], r['orientation_index'])) if accepted else None

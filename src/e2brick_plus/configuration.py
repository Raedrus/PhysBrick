"""Connector-relative articulation of new programs in an unchanged parent frame."""
from dataclasses import replace
from itertools import chain

import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import graph_fingerprint


def configuration_variants(action):
    """Change a single boundary joint, carrying the whole added group rigidly.

    Existing multiply-anchored programs are kept intact. Known internal edges
    are retained; incidental new contacts do not invent connector engagements.
    Every returned candidate still needs independent prefix physics checks.
    """
    from bricknet.graph import _edge_matrix, _part_info, _FIXED_ORIENTED
    graph, retained = action['graph'], action['retained_part_count']
    yield {**action, 'configuration': {'family': 'source', 'offset': [0., 0., 0.], 'source': True}}
    boundary = [i for i, e in enumerate(graph.edges) if (int(e['a']) < retained) != (int(e['b']) < retained)]
    if len(boundary) != 1:
        return
    index = boundary[0]
    edge = graph.edges[index]
    a, b = int(edge['a']), int(edge['b'])
    fixed_a = a < retained
    child = b if fixed_a else a
    family = str(edge['family'])
    if family in ('stud', 'axle'):
        offsets = [(0., degrees, 0.) for degrees in (-90, 90, 180)]
    elif family == 'hinge':
        offsets = [(0., degrees, 0.) for degrees in (-90, -60, -30, 30, 60, 90)]
    elif family == 'ball':
        offsets = [tuple(sign*30. if i == axis else 0. for i in range(3))
                   for axis in range(3) for sign in (-1, 1)]
    elif family == 'fixed':
        info = _part_info(graph.part_ids[a])
        if info.conns[int(edge['a_conn'])][1] in _FIXED_ORIENTED:
            return
        offsets = [tuple(sign*30. if i == axis else 0. for i in range(3))
                   for axis in range(3) for sign in (-1, 1)]
    else:
        return
    for offset in offsets:
        edges = graph.edges.copy()
        moved = graph.transforms.copy()
        rotation = Rotation.from_euler('xyz', offset, degrees=True)
        if family == 'fixed':
            parent = a if fixed_a else b
            port = int(edge['a_conn'] if fixed_a else edge['b_conn'])
            frame = graph.transforms[parent]@_part_info(graph.part_ids[parent]).frames[port]
            local = np.eye(4);local[:3, :3] = rotation.as_matrix()
            delta = frame@local@np.linalg.inv(frame)
        else:
            if family in ('stud', 'hinge'):
                edges[index]['yaw'] += np.deg2rad(offset[1])
            elif family == 'axle':
                edges[index]['rot'][0] += np.deg2rad(offset[1])
            else:
                original = Rotation.from_euler('xyz', edge['rot'])
                edges[index]['rot'] = (rotation*original).as_euler('xyz')
            relative = _edge_matrix(edges[index], graph.part_ids[a], graph.part_ids[b])
            target = graph.transforms[a]@relative if fixed_a else graph.transforms[b]@np.linalg.inv(relative)
            delta = target@np.linalg.inv(graph.transforms[child])
        moved[retained:] = delta@moved[retained:]
        candidate = replace(graph, edges=edges, transforms=moved)
        yield {**action, 'graph': candidate,
               'configuration': {'family': family, 'offset': list(offset), 'source': False}}


def expand_configurations(actions, maximum_pool=84):
    rows, seen = [], set()
    for action in actions:
        for candidate in configuration_variants(action):
            digest = graph_fingerprint(candidate['graph'])
            if digest in seen:
                continue
            seen.add(digest)
            rows.append(candidate)
            if len(rows) == maximum_pool:
                return rows
    return rows

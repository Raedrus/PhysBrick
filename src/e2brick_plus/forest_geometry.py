"""Exact composition of supported branches in one immutable world frame.

These are proposal rules. A ground candidate is not physically accepted here;
the independent executor still checks every intermediate prefix.
"""
from dataclasses import replace
from pathlib import Path
import bricknet
import numpy as np
from bricknet.core import Graph
from .physics_bricknet import collider_geometry


def edge_keys(graph):
    return {frozenset(((int(e['a']), int(e['a_conn'])),
                      (int(e['b']), int(e['b_conn'])))) for e in graph.edges}


def floor_distances(graph, resources):
    """Minimum height above fixed Y=0 floor, in LDU (LDraw Y points down)."""
    catalog = bricknet.load_catalog()
    result = []
    for pid, mat in zip(graph.part_ids, graph.transforms):
        vertices, _ = collider_geometry(str(Path(resources)/'cvx'/
                                      (catalog.id_to_stem[pid]+'.cvx.obj')))
        result.append(-float((vertices @ mat[:3, :3].T + mat[:3, 3])[:, 1].max()))
    return np.asarray(result)


def infer_extension(retained, part_ids, colors, transforms, *,
                    allow_ground=False, resources=None, floor_tolerance_ldu=.25):
    """Keep old components; each new component must attach or touch the floor.

    Exact full-precision parsing infers incidental contacts between previously
    separate branches, so a bridge can merge several observed components.
    """
    if not part_ids:
        raise ValueError('extension must add at least one part')
    n = len(retained.part_ids)
    combined = Graph(retained.part_ids+tuple(part_ids), retained.colors+tuple(colors),
                     np.concatenate([retained.transforms, np.asarray(transforms)]),
                     retained.edges, ())
    stems = bricknet.load_catalog().id_to_stem
    lines = []
    for pid, color, mat in zip(combined.part_ids, combined.colors, combined.transforms):
        values = ' '.join(format(float(v), '.17g') for v in [*mat[:3, 3], *mat[:3, :3].flat])
        lines.append(f'1 {color} {values} {stems[pid]}.dat')
    parsed = bricknet.parse_ldr('\n'.join(lines)+'\n')
    if parsed.part_ids != combined.part_ids or parsed.colors != combined.colors:
        raise ValueError('extension identity changed')
    if not np.allclose(parsed.transforms[:n], retained.transforms, atol=1e-7, rtol=0):
        raise ValueError('retained poses changed')
    if not edge_keys(retained).issubset(edge_keys(parsed)):
        raise ValueError('retained connector constraints lost')
    result = replace(parsed, transforms=combined.transforms)
    heights = None
    for component in parsed.components:
        if any(int(i) < n for i in component):
            continue
        if not allow_ground:
            raise ValueError('new component has no observed anchor')
        if resources is None:
            raise ValueError('ground proposal requires collider geometry')
        if heights is None:
            heights = floor_distances(result, resources)
        if not any(abs(heights[int(i)]) <= floor_tolerance_ldu for i in component):
            raise ValueError('new component has no ground candidate')
    return result


def branch_receipt(parent, endpoint, retained_count):
    """Count genuine merges of retained components, independent of part count."""
    from .decisions import subgraph
    retained = subgraph(parent, range(retained_count))
    old = [set(int(i) for i in c) for c in retained.components]
    old = [s for s in old if s]
    merges = sum(max(0, sum(bool(set(c) & s) for s in old)-1)
                 for c in endpoint.components)
    starts = sum(all(int(i) >= retained_count for i in c) for c in endpoint.components)
    return {'components_before': len(old), 'components_after': len(endpoint.components),
            'merged_retained_components': merges, 'new_separate_components': starts}

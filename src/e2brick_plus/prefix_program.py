"""Native typed-interface autoregressive programs in an immutable observed frame.

Parsing/realization is independent of static acceptance. Source teacher labels
describe structural completions, not certified assembly trajectories.
"""
from collections import Counter
from dataclasses import replace
import hashlib
import numpy as np
import bricknet
from bricknet.core import Part, Tree
from bricknet.tree import i2id, parse_node, parse_edge, serialize_tree
from bricknet.graph import _make_tree_edge, _tree_edge_row, _EDGE_DT, _edge_matrix
from .decisions import subgraph
from .forest_geometry import infer_extension, floor_distances, edge_keys


def node_line(pid, color, index):
    cat = bricknet.load_catalog()
    return f'{i2id(index)} {cat.id_to_name[pid]} | {cat.code_to_color.get(color, "code:"+str(color))}'


def pose_line(mat):
    return ' '.join(format(float(x), '.3f') for x in [*mat[:3, 3], *mat[:3, :3].ravel()])


def source_order(graph, resources, variant=0):
    """Floor seeds first, then a low connected frontier; vary tie priorities."""
    heights = floor_distances(graph, resources)
    floor = set(int(i) for i in np.flatnonzero(abs(heights) <= .25))
    priority = lambda j: (hashlib.sha256(f'{variant}:{j}'.encode()).hexdigest(), j)
    order = sorted(floor, key=priority)
    if not order:
        raise ValueError('source has no fixed-floor part')
    while len(order) < len(graph.part_ids):
        seen = set(order)
        neighbors = {int(e['b']) for e in graph.edges if int(e['a']) in seen}
        neighbors |= {int(e['a']) for e in graph.edges if int(e['b']) in seen}
        choices = neighbors - seen
        if not choices:
            raise ValueError('source has an ungrounded disconnected component')
        order.append(min(choices, key=lambda j: (round(float(heights[j]), 2), priority(j))))
    return order


def target_program(graph, order, cut, resources, maximum=3):
    """Supervise native connections, with absolute GROUND only for floor seeds."""
    if cut == len(order):
        return 'STOP\n'
    parts = tuple(Part(graph.part_ids[i], graph.colors[i]) for i in order)
    remap = {old: new for new, old in enumerate(order)}
    lines = []
    for index in range(cut, min(cut + maximum, len(order))):
        node = order[index]
        candidates = []
        for e in graph.edges:
            a, b = int(e['a']), int(e['b'])
            if b == node and remap[a] < index:
                candidates.append((remap[a], e, True))
            elif a == node and remap[b] < index:
                candidates.append((remap[b], e, False))
        lines.append(node_line(parts[index].part_id, parts[index].color, index))
        if candidates:
            par, e, forward = min(candidates, key=lambda t: t[0])
            edge = _make_tree_edge(e, par, index, forward, graph.part_ids)
            # Native serializer indexes parts/edges positionally, so serialize
            # a dummy root+child edge solely to obtain its connection line.
            # Colors are irrelevant to the edge serializer; use a known native
            # color here because source nodes can use extended integer colors.
            edge_text = serialize_tree(Tree((Part(parts[0].part_id,15), Part(parts[index].part_id,15)), (edge,))).splitlines()[-1]
            lines.append(edge_text)
        else:
            if abs(float(floor_distances(subgraph(graph, [node]), resources)[0])) > .25:
                raise ValueError('teacher would seed a floating branch')
            lines.append('GROUND ' + pose_line(graph.transforms[node]))
    return '\n'.join(lines) + '\nEND\n'


def prompt(graph, caption, scaffold=None):
    lines = ['Continue a LEGO assembly. Generate up to three new native node/connection pairs.',
             'Use GROUND plus a rigid pose only for a new floor branch. END closes a chunk. STOP finishes the assembly.',
             'CAPTION ' + caption, 'OBSERVED']
    for i, (pid, color, mat) in enumerate(zip(graph.part_ids, graph.colors, graph.transforms)):
        lines += [node_line(pid, color, i), 'POSE ' + pose_line(mat)]
    for e in graph.edges:
        lines.append('LINK ' + ' '.join(str(int(e[k])) for k in ('a','a_conn','b','b_conn')) + ' ' + str(e['family']))
    lines.append('SCAFFOLD')
    if scaffold is None:
        lines.append('none')
    else:
        # Regions of an independently retrieved TRAIN hypothesis, never a
        # query reference. Sample evenly to cap the context, retaining extents.
        indices = np.unique(np.linspace(0, len(scaffold.part_ids)-1, min(12,len(scaffold.part_ids))).astype(int))
        lines.append(f'{len(scaffold.part_ids)} parts; regions')
        for j in indices:
            lines += [node_line(scaffold.part_ids[j], scaffold.colors[j], int(j)),
                      'AT ' + ' '.join(f'{x:.1f}' for x in scaffold.transforms[j,:3,3])]
    return '\n'.join(lines) + '\nNEXT\n'


def realize_program(parent, text, resources, maximum=3, max_parts=32):
    """Return a proposal, pure STOP, or an explicit error; never partial salvage."""
    cat = bricknet.load_catalog()
    lines = text.strip().splitlines()
    if lines == ['STOP']:
        return None, {'kind':'STOP', 'parts':0}
    if not lines or lines[-1] != 'END':
        raise ValueError('missing complete END or pure STOP')
    lines = lines[:-1]
    if not lines or len(lines) % 2 or len(lines)//2 > maximum:
        raise ValueError('invalid chunk length')
    if len(parent.part_ids) + len(lines)//2 > max_parts:
        raise ValueError('state part cap')
    current = parent
    families = Counter()
    for node, connection in zip(lines[::2], lines[1::2]):
        if ' | code:' in node:
            left, color = node.rsplit(' | code:',1)
            # Keep the native part-name parser; only the integer color literal
            # extends the native vocabulary for real SFT LDraw colors.
            parsed = parse_node(left+' | '+next(iter(cat.color_to_code)),cat)
            color = int(color)
            if color<0:raise ValueError('negative color code')
            part = Part(parsed.part_id,color)
        else:part = parse_node(node, cat)
        if connection.startswith('GROUND '):
            values = np.asarray([float(x) for x in connection[7:].split()])
            if len(values)!=12 or not np.isfinite(values).all():
                raise ValueError('invalid GROUND pose')
            mat = np.eye(4); mat[:3,3] = values[:3]; mat[:3,:3] = values[3:].reshape(3,3)
            if not np.allclose(mat[:3,:3].T @ mat[:3,:3], np.eye(3), atol=.002):
                raise ValueError('GROUND is not rigid')
            # Roundoff in textual rotations is normalized, never translated or
            # seated. Reflections are permitted by the underlying LDraw codec.
            u, _, v = np.linalg.svd(mat[:3,:3]); mat[:3,:3] = u @ v
            current = infer_extension(current,(part.part_id,),(part.color,),mat[None],
                                      allow_ground=True,resources=resources)
            families['ground'] += 1
        else:
            parts = [Part(pid,c) for pid,c in zip(current.part_ids,current.colors)]
            edge = parse_edge(connection, parts, part.part_id, cat)
            n = len(parts)
            row = np.asarray([_tree_edge_row(edge, edge.parent, n, parts[edge.parent].part_id, part.part_id)],dtype=_EDGE_DT)[0]
            a, b = int(row['a']), int(row['b'])
            pid_a = part.part_id if a==n else parts[a].part_id
            pid_b = part.part_id if b==n else parts[b].part_id
            relative = _edge_matrix(row,pid_a,pid_b)
            mat = current.transforms[edge.parent] @ (relative if a==edge.parent else np.linalg.inv(relative))
            candidate = infer_extension(current,(part.part_id,),(part.color,),mat[None])
            requested = frozenset(((a,int(row['a_conn'])),(b,int(row['b_conn']))))
            if requested not in edge_keys(candidate):
                raise ValueError('decoded connection not inferred')
            current = candidate; families[str(row['family'])] += 1
    return current, {'kind':'PROGRAM','parts':len(lines)//2,'families':dict(families)}

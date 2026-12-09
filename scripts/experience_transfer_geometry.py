"""Visible typed frames, correspondence rules and rollback-choice inputs."""
import numpy as np
from bricknet.graph import _part_info

from e2brick_plus.connector_ranker import ground_request
from e2brick_plus.decisions import graph_from_payload, subgraph
from e2brick_plus.future_experience import shared_inventory
from e2brick_plus.interface_generation import exposed_ports
from e2brick_plus.physics_bricknet import collider_geometry


def anchor_frame(graph, site):
    node, port = site
    return graph.transforms[node] @ _part_info(graph.part_ids[node]).frames[port]


def typed(graph, site):
    node, port = site
    data = _part_info(graph.part_ids[node]).conns[port]
    return tuple(str(value) for value in data[:3])


def site_role(graph, site, goal, protected):
    anchor = anchor_frame(graph, goal)
    frame = anchor_frame(graph, site)
    local = np.linalg.solve(anchor, frame)
    node, _ = site
    return dict(site=list(site), type=list(typed(graph, site)), offset=local[:3, 3].tolist(),
                axes=local[:3, :3].tolist(), vertical=float(frame[1, 1]),
                part_id=int(graph.part_ids[node]), on_anchor=node == goal[0],
                protected=node < protected)


def port_delta(before, base, after):
    def body_ports(graph):
        return {(n, p) for n, pid in enumerate(graph.part_ids)
                for p in range(len(_part_info(pid).conns))}
    b, c, a = (set(exposed_ports(g)) for g in (before, base, after))
    before_ports, base_ports = body_ports(before), body_ports(base)
    return dict(retained=sorted(before_ports & base_ports),
                removed=sorted(before_ports - base_ports),
                retained_open=sorted(b & c & a), reopened=sorted(c - b),
                consumed=sorted(c - a), newly_open=sorted(a - c))


def query_state(row):
    graph = graph_from_payload(row['fork'])
    protected = len(row['parent']['part_ids'])
    return graph, protected, ground_request(graph, row['caption'])


def rollback_inputs(graph, protected, goal, resources):
    """Only prefix geometry. Measure blocker overlap before and after the eligible cut."""
    if goal is None or len(graph.part_ids) <= protected:
        return None
    import bricknet
    catalog = bricknet.load_catalog()
    anchor = anchor_frame(graph, goal)
    base = subgraph(graph, range(len(graph.part_ids) - 1))
    position = graph.transforms[:, :3, 3]
    removed = len(graph.part_ids) - 1
    result = [float(goal in exposed_ports(graph)), float(goal in exposed_ports(base)),
              min(1., len(graph.part_ids) / 16), min(1., (removed - protected + 1) / 4),
              float(goal[0] < protected), float(abs(anchor[1, 1])),
              min(2., np.linalg.norm(position[removed] - anchor[:3, 3]) / 40.)]
    for n in (goal[0], removed):
        pid = graph.part_ids[n]
        path = resources / 'cvx' / (catalog.id_to_stem[pid] + '.cvx.obj')
        vertices, _ = collider_geometry(str(path))
        pose = graph.transforms[n]
        points = (vertices @ pose[:3, :3].T + pose[:3, 3] - anchor[:3, 3]) @ anchor[:3, :3]
        lo, hi = points.min(0), points.max(0)
        result.extend(np.clip(lo / 40, -4, 4).tolist())
        result.extend(np.clip(hi / 40, -4, 4).tolist())
        result.append(float(all(lo[[0, 2]] <= 10) and all(hi[[0, 2]] >= -10)))
    return result


def deterministic_match(role, candidates):
    def distance(other):
        delta = np.linalg.norm(np.asarray(role['offset']) - other['offset']) / 20
        axis = float(np.dot(np.asarray(role['axes'])[:, 1], np.asarray(other['axes'])[:, 1]))
        return float(delta + 1 - axis + .35 * (role['protected'] != other['protected']))
    eligible = [(distance(c), c['site']) for c in candidates
                if c['type'] == role['type'] and c['on_anchor'] == role['on_anchor']]
    ranked = sorted(eligible)
    if not ranked or ranked[0][0] > 2.0:
        return dict(status='UNMATCHED', site=None, ranked=ranked[:5])
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] <= .13:
        return dict(status='AMBIGUOUS', site=None, ranked=ranked[:5])
    return dict(status='MATCH', site=ranked[0][1], ranked=ranked[:5])


def reference_match(role, candidates):
    """Independent exact projected role relation on the local stud grid.

    Azimuth is deliberately unspecified. More than one exact geometric
    correspondence is an ambiguity, including rotational symmetry.
    """
    def signature(port):
        x, y, z = port['offset']
        return (tuple(port['type']), port['on_anchor'], port['protected'],
                round(y, 1), round(x*x + z*z, 1), round(port['axes'][1][1], 2),
                round(port['vertical'], 2))
    matching = [c['site'] for c in candidates if signature(c) == signature(role)]
    if len(matching) == 1:
        return dict(status='MATCH', site=matching[0], equivalent=matching)
    return dict(status='AMBIGUOUS' if matching else 'UNMATCHED', site=None, equivalent=matching)


def correspondence(graph, protected, goal, donor):
    cut = donor['repair_cut']
    if cut > len(graph.part_ids) - protected or goal[0] >= len(graph.part_ids) - cut:
        return dict(cut=cut, deterministic=dict(status='NOT_ADMISSIBLE', site=None),
                    reference=dict(status='NOT_ADMISSIBLE', site=None), wrong=None)
    base = subgraph(graph, range(len(graph.part_ids) - cut)) if cut else graph
    candidates = [site_role(base, site, goal, protected) for site in exposed_ports(base) if site != goal]
    role = donor['repair_role']
    deterministic = deterministic_match(role, candidates)
    reference = reference_match(role, candidates)
    forbidden = (deterministic['site'], reference['site'])
    wrong = min((c for c in candidates if c['type'] == role['type'] and c['site'] not in forbidden),
                key=lambda c: (c['on_anchor'] == role['on_anchor'],
                               abs(c['vertical'] - role['vertical']), c['site']), default=None)
    return dict(cut=cut, deterministic=deterministic, reference=reference,
                wrong=None if wrong is None else wrong['site'])


def shortlisting(graph, protected, goal, case, caption, donors):
    if goal is None:
        return []
    visible_type = typed(graph, goal)
    visible_open = goal in exposed_ports(graph)
    score = []
    query_words = set(caption.lower().split())
    for donor in donors:
        if donor['source_id'] == case['source_id'] or donor['group_id'] == case['group_id']:
            continue
        if max(shared_inventory(graph.part_ids, donor[field])
               for field in ('inventory', 'observed_inventory')) >= .8:
            continue
        previous = donor['goal_role']
        if tuple(previous['type']) != visible_type or donor['repair_cut'] > len(graph.part_ids) - protected:
            continue
        overlap = len(query_words & set(donor['caption'].lower().split()))
        ordering = (int(previous['open'] != visible_open),
                    int(previous['part_id'] != graph.part_ids[goal[0]]), -overlap, donor['id'])
        score.append((ordering, donor))
    return [donor for _, donor in sorted(score)]

"""Rigid, revisable whole-assembly proposals for general catalog parts.

Scaffolds are fallible planning inputs, never reference assemblies. Their soft
spatial matching permits substitute parts; only the independent executor can
accept an actual addition. No physical part is scaled or reseated here.
"""
from collections import Counter, deque
from dataclasses import dataclass, replace
import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from bricknet.graph import _part_info

from .dataset import graph_fingerprint
from .decisions import graph_from_payload, graph_payload, subgraph
from .interface_generation import exposed_ports
from .forest_programs import apply_program
from .forest_geometry import infer_extension,floor_distances,branch_receipt

SCAFFOLD_DIM = 160
FAMILIES = ('stud', 'hinge', 'axle', 'ball', 'fixed')


def geometry_matches(observed, goal, scale):
    """One-to-one soft region matching, independent of part identity/color."""
    a, b = observed.transforms[:, :3, 3], goal.transforms[:, :3, 3]
    distances = np.linalg.norm(a[:, None] - b[None], axis=-1)
    weights = np.exp(-.5 * (distances / scale) ** 2)
    rows, cols = linear_sum_assignment(-weights)
    keep = weights[rows, cols] >= np.exp(-2.)
    pairs = [(int(i), int(j), float(weights[i, j]))
             for i, j in zip(rows[keep], cols[keep])]
    total = sum(x[2] for x in pairs)
    return {'coverage': total / len(b), 'precision': total / len(a),
            'potential': 2 * total / (len(a) + len(b)), 'pairs': pairs,
            'nearest_mean': float(distances.min(axis=1).mean() / scale)}


def construction_levels(graph, root):
    adjacency = [set() for _ in graph.part_ids]
    for e in graph.edges:
        a, b = int(e['a']), int(e['b'])
        adjacency[a].add(b); adjacency[b].add(a)
    order, seen, queue, depth = [], {root}, deque([root]), {root: 0}
    while queue:
        a = queue.popleft(); order.append(a)
        for b in sorted(adjacency[a], key=lambda i: (-graph.transforms[i, 1, 3], i)):
            if b not in seen:
                seen.add(b); depth[b] = depth[a] + 1; queue.append(b)
    for seed in range(len(graph.part_ids)):
        if seed in seen:continue
        seen.add(seed);queue.append(seed);depth[seed]=0
        while queue:
            a=queue.popleft();order.append(a)
            for b in sorted(adjacency[a]):
                if b not in seen:
                    seen.add(b);depth[b]=depth[a]+1;queue.append(b)
    return order, depth, adjacency


@dataclass
class Scaffold:
    id: str
    source_id: str
    source_group: str
    origin: str
    graph: object
    similarity: float
    alignment_score: float
    anchor: tuple
    scale: float
    order: list
    depth: dict

    def receipt(self):
        return {'scaffold_id': self.id, 'source_id': self.source_id,
                'source_group': self.source_group, 'origin': self.origin,
                'caption_similarity': self.similarity,
                'alignment_score': self.alignment_score, 'anchor': list(self.anchor),
                'region_scale_ldu': self.scale, 'parts': len(self.graph.part_ids),
                'graph': graph_payload(self.graph), 'construction_order': self.order,
                'construction_depth': self.depth, 'rigid_alignment_only': True}


def aligned_scaffolds(parent, caption_vector, records, query_source, query_group,
                      *, maximum=3, retrieval_limit=5):
    """Retrieve TRAIN proposals or this query's caption-generated proposals.

    Enforce the data boundary here, rather than trusting retrieval callers.
    Alignment uses observed parts/ports and proposal geometry only.
    """
    allowed = []
    for r in records:
        own = r['source_id'] == query_source and r['origin'] == 'QUERY_NATIVE'
        if not own and (r['split'] != 'TRAIN' or r['group_id'] == query_group):
            continue
        if r['source_id'] == query_source and not own:
            continue
        similarity = float(np.dot(caption_vector, r['caption_vector']))
        allowed.append((similarity, r))
    allowed.sort(key=lambda x: (-x[0], x[1]['id']))
    # Include both query-native hypotheses when available, and retrieved shapes.
    chosen = allowed[:retrieval_limit]
    result, seen = [], set()
    for similarity, r in chosen:
        g = graph_from_payload(r['graph'])
        points = g.transforms[:, :3, 3]
        if len(points) > 1:
            d = np.linalg.norm(points[:, None] - points[None], axis=-1)
            np.fill_diagonal(d, np.inf)
            scale = float(np.clip(np.median(d.min(1)), 12., 50.))
        else:
            scale = 20.
        anchors = []
        for a, pid in enumerate(parent.part_ids):
            for b, gp in enumerate(g.part_ids):
                if pid == gp:
                    anchors.append((a, b, -1, -1, parent.transforms[a] @ np.linalg.inv(g.transforms[b]), 1.))
        # Connector-frame alignment supports substitution when no shared ID exists.
        if not anchors:
            for a, ac in exposed_ports(parent)[:12]:
                ca = _part_info(parent.part_ids[a])
                for b, gp in enumerate(g.part_ids):
                    info = _part_info(gp)
                    for bc, conn in enumerate(info.conns):
                        if ca.conns[ac][:3] == conn[:3]:
                            transform = parent.transforms[a] @ ca.frames[ac] @ np.linalg.inv(g.transforms[b] @ info.frames[bc])
                            anchors.append((a, b, ac, bc, transform, .9))
                            break
                    if len(anchors) >= 48:
                        break
                if len(anchors) >= 48:
                    break
        candidates = []
        for a, b, ac, bc, transform, identity_bonus in anchors[:96]:
            aligned = replace(g, transforms=transform @ g.transforms)
            match = geometry_matches(parent, aligned, scale)
            # A proposal below the observed floor is less useful, not forbidden.
            floor_fraction = float((aligned.transforms[:, 1, 3] > 30).mean())
            value = match['precision'] + .1 * identity_bonus - .15 * floor_fraction
            candidates.append((value, a, b, ac, bc, aligned))
        for value, a, b, ac, bc, aligned in sorted(candidates, key=lambda x: -x[0])[:2]:
            digest = graph_fingerprint(aligned)
            if digest in seen:
                continue
            seen.add(digest); order, depth, _ = construction_levels(aligned, b)
            result.append(Scaffold(r['id'] + ':' + digest[:16], r['source_id'], r['group_id'],
                                   r['origin'], aligned, similarity, value,
                                   (a, b, ac, bc), scale, order, depth))
    result.sort(key=lambda s: (-(s.similarity + .3 * s.alignment_score), s.id))
    # Retain distinct whole-assembly hypotheses before second alignments.
    distinct, extra, ids = [], [], set()
    for s in result:
        key = s.id.split(':')[0]
        (extra if key in ids else distinct).append(s); ids.add(key)
    return (distinct + extra)[:maximum]


def scaffold_actions(parent, scaffold, *, maximum=28, max_parts=32, minimum_retained=1,
                     eligible_ids=None, resources=None):
    """Realize connected one-to-three-part frontier chunks at matching ports."""
    goal = scaffold.graph
    result, errors, seen = [], Counter(), set()
    modes = [('continue', parent)]
    for rollback in (1, 2):
        if len(parent.part_ids) - rollback >= minimum_retained:
            g = subgraph(parent, range(len(parent.part_ids) - rollback))
            if g.components:
                modes.append((f'rebuild_last_{rollback}', g))
    for mode, retained in modes:
        match = geometry_matches(retained, goal, scaffold.scale)
        # Stricter anchor matching than the soft shape objective.
        mapping = {j: i for i, j, w in match['pairs'] if w > .6}
        exposed = set(exposed_ports(retained))
        order_rank = {v: i for i, v in enumerate(scaffold.order)}
        frontiers = []
        for e in goal.edges:
            for a, b, ac in [(int(e['a']), int(e['b']), int(e['a_conn'])),
                             (int(e['b']), int(e['a']), int(e['b_conn']))]:
                if a in mapping and b not in mapping:
                    frontiers.append((order_rank.get(b, 999), a, b, ac))
        for _, a, b, ac in sorted(frontiers):
            node = mapping[a]
            source_info = _part_info(goal.part_ids[a])
            target_info = _part_info(retained.part_ids[node])
            ports = [ac] if goal.part_ids[a] == retained.part_ids[node] else [
                i for i, c in enumerate(target_info.conns)
                if c[:3] == source_info.conns[ac][:3]]
            for port in ports:
                if (node, port) not in exposed:
                    continue
                nodes, visited = [a, b], set(mapping) | {b}
                for _growth in range(3):
                    if len(retained.part_ids) + len(nodes) - 1 > max_parts:
                        break
                    if eligible_ids is not None and any(goal.part_ids[k] not in eligible_ids for k in nodes[1:]):
                        break
                    motif = subgraph(goal, nodes)
                    motif = replace(motif, transforms=np.linalg.inv(motif.transforms[0]) @ motif.transforms)
                    program = {'graph': graph_payload(motif), 'source_anchor_conn': ac}
                    try:
                        graph = apply_program(retained, program, node, port)
                    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
                        errors[str(exc)] += 1
                    else:
                        digest = graph_fingerprint(graph)
                        if digest not in seen:
                            seen.add(digest)
                            result.append({'mode': mode, 'common_parent_sha256': graph_fingerprint(parent),
                                'retained_parent_sha256': graph_fingerprint(retained),
                                'retained_part_count': len(retained.part_ids), 'program_id': digest,
                                'program_source_id': scaffold.source_id, 'program_group_id': scaffold.source_group,
                                'anchor': node, 'anchor_connector': port,
                                'caption_jaccard': scaffold.similarity, 'mechanism': 'global_scaffold_chunk',
                                'added_part_count': len(nodes) - 1, 'graph': graph,
                                'scaffold_id': scaffold.id, 'goal_nodes': nodes[1:]})
                            if len(result) >= maximum:
                                break
                    neighbors = {int(e['b']) for e in goal.edges if int(e['a']) in nodes[1:]}
                    neighbors |= {int(e['a']) for e in goal.edges if int(e['b']) in nodes[1:]}
                    options = sorted(neighbors - visited, key=lambda i: order_rank.get(i, 999))
                    if not options:
                        break
                    nodes.append(options[0]); visited.add(options[0])
    # Missing scaffold regions can start their own grounded branch. Their world
    # poses come from the rigid plan; no per-piece seating or target is used.
    if resources is not None and len(parent.part_ids)<max_parts:
        match=geometry_matches(parent,goal,scaffold.scale)
        used={j for _,j,w in match['pairs'] if w>.6}
        heights=floor_distances(goal,resources)
        for node in scaffold.order:
            if node in used or abs(heights[node])>.25:
                continue
            if eligible_ids is not None and goal.part_ids[node] not in eligible_ids:
                continue
            try:
                graph=infer_extension(parent,(goal.part_ids[node],),(goal.colors[node],),
                    goal.transforms[node:node+1],allow_ground=True,resources=resources)
            except (ValueError,KeyError,np.linalg.LinAlgError) as exc:
                errors[str(exc)]+=1;continue
            digest=graph_fingerprint(graph)
            if digest in seen:continue
            seen.add(digest)
            result.append({'mode':'continue','common_parent_sha256':graph_fingerprint(parent),
                'retained_parent_sha256':graph_fingerprint(parent),
                'retained_part_count':len(parent.part_ids),'program_id':digest,
                'program_source_id':scaffold.source_id,'program_group_id':scaffold.source_group,
                'anchor':0,'anchor_connector':-1,'caption_jaccard':scaffold.similarity,
                'mechanism':'global_ground_branch','added_part_count':1,'graph':graph,
                'scaffold_id':scaffold.id,'goal_nodes':[node]})
    # Allocate space to both frontier growth and ground branches rather than
    # letting a large connected frontier consume the entire proposal budget.
    ground=[a for a in result if a['mechanism']=='global_ground_branch']
    attached=[a for a in result if a['mechanism']!='global_ground_branch']
    result=[]
    from itertools import zip_longest
    for pair in zip_longest(attached,ground):
        result.extend(a for a in pair if a is not None)
    return result[:maximum],dict(errors)



def scaffold_descriptor(parent, endpoint, scaffold):
    """Pre-check geometric conditioning, with no outcome/image/check targets."""
    if scaffold is None:
        return np.zeros(SCAFFOLD_DIM, np.float32)
    goal, scale = scaffold.graph, scaffold.scale
    p, e = geometry_matches(parent, goal, scale), geometry_matches(endpoint, goal, scale)
    origin = parent.transforms[0, :3, 3]
    points = goal.transforms[:, :3, 3]
    used = {j for _, j, w in p['pairs'] if w > .6}
    values = [p['coverage'], p['precision'], p['potential'], e['coverage'], e['precision'], e['potential'],
              e['potential']-p['potential'], e['coverage']-p['coverage'],
              len(parent.part_ids)/32, len(endpoint.part_ids)/32, len(goal.part_ids)/96,
              scale/100, scaffold.similarity, scaffold.alignment_score, p['nearest_mean'], e['nearest_mean']]
    # Sixteen ordered regions expose location, frontier progress and typed joints.
    partitions = np.array_split(np.asarray(scaffold.order, int), 16)
    for indices in partitions:
        if not len(indices):
            values.extend([0.] * 9); continue
        center = (points[indices].mean(0) - origin) / 100
        families = Counter(str(x['family']) for x in goal.edges
                           if int(x['a']) in indices or int(x['b']) in indices)
        values.extend([*center, sum(int(i) in used for i in indices)/len(indices),
                       *[families[f]/max(1, sum(families.values())) for f in FAMILIES]])
    value = np.asarray(values, np.float32)
    assert value.shape == (SCAFFOLD_DIM,)
    return value


class ForestPlanner:
    """Revision responds to committed stagnation and available geometric growth."""
    def __init__(self, hypotheses, *, revisable=True, minimum_retained=1, resources=None):
        self.resources=resources
        self.hypotheses = hypotheses; self.active = 0; self.revisable = revisable
        self.minimum_retained = minimum_retained; self.stagnation = 0; self.history = []
        self.blocked = {}

    @property
    def scaffold(self):
        return self.hypotheses[self.active] if self.hypotheses else None

    def note_commit(self, parent, endpoint):
        if self.scaffold is None:
            return
        s = self.scaffold
        gain = geometry_matches(endpoint, s.graph, s.scale)['potential'] - geometry_matches(parent, s.graph, s.scale)['potential']
        self.stagnation = self.stagnation + 1 if gain < .005 else 0

    def actions(self, parent, *, maximum=28, max_parts=32, eligible_ids=None):
        if not self.hypotheses:
            return [], {'active': None, 'revision': False, 'reason': 'NO_ALIGNABLE_ALLOWED_PROPOSAL'}
        evaluated = []
        blocked = self.blocked.get(graph_fingerprint(parent), set())
        indices = [i for i in range(len(self.hypotheses)) if i not in blocked or i == self.active] if self.revisable else [self.active]
        for index in indices:
            s = self.hypotheses[index]
            actions, errors = scaffold_actions(parent, s, maximum=maximum, max_parts=max_parts,
                minimum_retained=self.minimum_retained, eligible_ids=eligible_ids,resources=self.resources)
            before = geometry_matches(parent, s.graph, s.scale)['potential']
            gain = max([geometry_matches(a['graph'], s.graph, s.scale)['potential']-before for a in actions], default=-1.)
            evaluated.append((index, actions, errors, gain))
        active = next(r for r in evaluated if r[0] == self.active)
        best = max(evaluated, key=lambda r: (r[3], -r[0]))
        previous = self.active
        if self.revisable and best[0] != previous and (not active[1] or self.stagnation >= 2) and best[3] > active[3] + .01:
            self.active = best[0]; self.stagnation = 0; active = best
        record = {'active': self.scaffold.id, 'revision': self.active != previous,
                  'previous': self.hypotheses[previous].id,
                  'reason': 'BLOCKED_OR_STALLED_FRONTIER' if self.active != previous else 'CONTINUE_PLAN',
                  'stagnation': self.stagnation, 'frontier_gain': active[3],
                  'parse_errors': active[2], 'returned': len(active[1])}
        self.history.append(record)
        return active[1], record

    def recover(self, parent, attempts, *, max_parts=32, eligible_ids=None):
        """Use only already observed absence of an accepted candidate to replan."""
        if not self.revisable or not self.hypotheses:
            return False
        blocked = self.blocked.setdefault(graph_fingerprint(parent), set())
        blocked.add(self.active)
        choices = []
        for index, s in enumerate(self.hypotheses):
            if index in blocked:
                continue
            actions, _ = scaffold_actions(parent, s, maximum=8, max_parts=max_parts,
                minimum_retained=self.minimum_retained, eligible_ids=eligible_ids,resources=self.resources)
            if actions:
                before = geometry_matches(parent, s.graph, s.scale)['potential']
                gain = max(geometry_matches(a['graph'], s.graph, s.scale)['potential']-before for a in actions)
                choices.append((gain, index))
        if not choices:
            return False
        previous = self.active; self.active = max(choices)[1]; self.stagnation = 0
        self.history.append({'active':self.scaffold.id,'previous':self.hypotheses[previous].id,
            'revision':True,'reason':'OBSERVED_CHECKER_REJECTION','attempt_statuses':dict(Counter(a['status'] for a in attempts)),
            'state_sha256':graph_fingerprint(parent),'committed_rejected_state':False})
        return True

    def heuristic(self, parent, action):
        if self.scaffold is None:
            return 0.
        s = self.scaffold
        p = geometry_matches(parent, s.graph, s.scale)
        e = geometry_matches(action['graph'], s.graph, s.scale)
        # Coverage encourages useful intermediate subassemblies before completion.
        return 4*(e['potential']-p['potential']) + 2*(e['coverage']-p['coverage'])

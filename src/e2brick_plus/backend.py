"""Conservative checks around the pinned BrickNet backend.

Graph data remain authoritative: sampling a spanning tree does not preserve all
edges. Collision status is independent of future equilibrium/load checks.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from bricknet.core import Graph, _AXLE_MATES, _STUD_MATES
from bricknet.data import load_catalog, load_connector_list
from bricknet.graph import _FIXED_ORIENTED, _edge_matrix, decode_graph


@dataclass(frozen=True)
class Check:
    kind: str
    status: str
    reason: str
    details: dict

    def to_dict(self):
        return asdict(self)


def validate_graph(graph: Graph) -> Check:
    """Validate structure/connector semantics, not collision or physical behavior."""
    cat, connectors = load_catalog(), load_connector_list()
    n = len(graph.part_ids)
    if len(graph.colors) != n:
        return Check('connection', 'FAIL', 'part_color_length_mismatch', {})
    if any(not 0 <= p < len(cat.id_to_stem) for p in graph.part_ids):
        return Check('connection', 'FAIL', 'part_id_out_of_range', {})
    if graph.transforms is not None:
        mats = np.asarray(graph.transforms)
        if mats.shape != (n, 4, 4) or not np.isfinite(mats).all():
            return Check('connection', 'FAIL', 'invalid_transforms', {})
        if not np.allclose(mats[:, 3, :], [0, 0, 0, 1], atol=1e-8):
            return Check('connection', 'FAIL', 'nonhomogeneous_transform', {})
        rotations = mats[:, :3, :3]
        # LDraw permits mirrored part references: require orthogonality, abs(det)=1.
        if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6):
            return Check('connection', 'FAIL', 'nonorthogonal_transform', {})
    required = {'a', 'b', 'a_conn', 'b_conn', 'family', 'yaw', 'flip', 'rot'}
    if not required.issubset(graph.edges.dtype.names or ()):
        return Check('connection', 'FAIL', 'missing_edge_fields', {})
    adjacency = [set() for _ in range(n)]
    for i, e in enumerate(graph.edges):
        a, b, ac, bc = (int(e[k]) for k in ['a', 'b', 'a_conn', 'b_conn'])
        if a == b or min(a, b) < 0 or max(a, b) >= n:
            return Check('connection', 'FAIL', 'edge_node_out_of_range_or_self_edge', {'edge': i})
        ca, cb = connectors[graph.part_ids[a]], connectors[graph.part_ids[b]]
        if ac < 0 or bc < 0 or ac >= len(ca) or bc >= len(cb):
            return Check('connection', 'FAIL', 'connector_out_of_range', {'edge': i})
        ka, sa, pa, _, _ = ca[ac]
        kb, sb, pb, _, _ = cb[bc]
        fam = str(e['family'])
        normalize = lambda kind: 'stud' if kind in ('stud', 'hole') else kind
        if normalize(ka) != fam or normalize(kb) != fam:
            return Check('connection', 'FAIL', 'connector_family_mismatch', {'edge': i})
        if fam in ('stud', 'axle'):
            mates = _STUD_MATES if fam == 'stud' else _AXLE_MATES
            compatible = tuple(sorted([sa, sb])) in mates
        else:
            compatible = sa == sb and {pa, pb} == {'in', 'on'}
        if not compatible:
            return Check('connection', 'FAIL', 'incompatible_connector_pair', {'edge': i})
        if not np.isfinite(float(e['yaw'])) or not np.isfinite(e['rot']).all():
            return Check('connection', 'FAIL', 'nonfinite_joint_parameter', {'edge': i})
        adjacency[a].add(b)
        adjacency[b].add(a)
    actual, seen = set(), set()
    for start in range(n):
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            u = stack.pop()
            if u not in comp:
                comp.add(u)
                stack.extend(adjacency[u] - comp)
        seen.update(comp)
        actual.add(frozenset(comp))
    declared = [frozenset(c) for c in graph.components]
    if len(declared) != len(actual) or set(declared) != actual:
        return Check('connection', 'FAIL', 'incorrect_component_partition', {})
    return Check('connection', 'PASS', 'indices_and_mating_semantics_valid',
                 {'parts': n, 'edges': len(graph.edges), 'components': len(actual),
                  'joint_limits_and_physics': 'NOT_RUN'})


def check_edge_realization(graph: Graph, mats, atol: float = 1e-6) -> Check:
    """Check every stored edge, including those omitted by a spanning realization.

    Uses the pinned backend's canonical edge transforms, not a mechanical model.
    A FAIL here is a canonical-pose discrepancy, not proof of invalid mating;
    some fixed connector subtypes intentionally do not constrain orientation.
    CAD-derived graphs can have fitting residuals; do not silently loosen atol.
    """
    semantic = validate_graph(graph)
    if semantic.status != 'PASS':
        return Check('realization', 'FAIL', semantic.reason, semantic.details)
    mats = np.asarray(mats)
    if mats.shape != (len(graph.part_ids), 4, 4) or not np.isfinite(mats).all():
        return Check('realization', 'FAIL', 'invalid_realized_transforms', {})
    residuals = []
    for i, e in enumerate(graph.edges):
        a, b = int(e['a']), int(e['b'])
        relative = _edge_matrix(e, graph.part_ids[a], graph.part_ids[b])
        residual = float(np.abs(mats[a] @ relative - mats[b]).max())
        if residual > atol:
            residuals.append({'edge': i, 'max_abs_matrix_residual': residual})
    return Check('realization', 'FAIL' if residuals else 'PASS',
                 'edge_constraints_inconsistent' if residuals else 'all_stored_edges_realized',
                 {'atol': atol, 'violations': residuals, 'edges_checked': len(graph.edges)})


def realize_graph(graph: Graph):
    """Return (pose receipt, matrices or None), without inventing missing frames."""
    checked = validate_graph(graph)
    if checked.status != 'PASS':
        return Check('pose', 'FAIL', checked.reason, checked.details), None
    if graph.transforms is not None:
        return Check('pose', 'PASS', 'stored_absolute_poses_preserved', {}), graph.transforms.copy()
    if len(graph.components) != 1:
        return Check('pose', 'UNKNOWN', 'components_have_no_shared_frame', {}), None
    connectors = load_connector_list()
    ambiguous = []
    for i, edge in enumerate(graph.edges):
        if edge['family'] == 'fixed':
            con = connectors[graph.part_ids[int(edge['a'])]][int(edge['a_conn'])]
            if con[1] not in _FIXED_ORIENTED:
                ambiguous.append(i)
    if ambiguous:
        return Check('pose', 'UNKNOWN', 'rootless_fixed_orientation_underdetermined',
                     {'edges': ambiguous}), None
    mats = np.asarray(decode_graph(graph))
    consistency = check_edge_realization(graph, mats)
    if consistency.status != 'PASS':
        return Check('pose', 'UNKNOWN', 'canonical_walk_does_not_satisfy_all_edges',
                     consistency.details), None
    return Check('pose', 'PASS', 'canonical_single_component_poses',
                 {'root': 'identity_by_convention', 'world_support': 'NOT_ASSIGNED'}), mats


def check_collision(part_ids, mats, resource_root: Path) -> Check:
    """Missing colliders and backend errors cannot become a collision PASS."""
    from bricknet.collision import check_placements, data_dir
    if Path(data_dir()).resolve() != resource_root.resolve():
        raise ValueError('BRICKNET_DATA must identify the registered resource root')
    cat = load_catalog()
    if any(not 0 <= pid < len(cat.id_to_stem) for pid in part_ids):
        return Check('collision', 'FAIL', 'part_id_out_of_range', {})
    mats = np.asarray(mats)
    if mats.shape != (len(part_ids), 4, 4) or not np.isfinite(mats).all():
        return Check('collision', 'FAIL', 'invalid_placements', {})
    rotations = mats[:, :3, :3]
    if (not np.allclose(mats[:, 3, :], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6)):
        return Check('collision', 'FAIL', 'nonrigid_placements', {})
    if not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-6):
        return Check('collision', 'UNKNOWN', 'mirrored_placements_not_supported_by_bullet_pose', {})
    missing = sorted({cat.id_to_stem[pid] for pid in part_ids
                      if not (resource_root / 'cvx' / (cat.id_to_stem[pid] + '.cvx.obj')).is_file()})
    if missing:
        return Check('collision', 'UNKNOWN', 'missing_colliders', {'stems': missing})
    try:
        bad = check_placements(part_ids, mats)
    except (OSError, RuntimeError) as exc:
        return Check('collision', 'UNKNOWN', 'backend_error', {'message': str(exc)})
    if bad is None:
        return Check('collision', 'UNKNOWN', 'backend_reported_unchecked', {})
    return Check('collision', 'FAIL' if bad else 'PASS',
                 'colliding_placements' if bad else 'no_collision_detected',
                 {'indices': list(bad), 'tau_ldu': 1.0, 'physical_equilibrium': 'NOT_RUN'})


def physical_check_not_implemented() -> Check:
    return Check('physical', 'NOT_RUN', 'generalized_checker_not_implemented', {})

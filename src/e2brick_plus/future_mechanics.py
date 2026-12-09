"""Named, fixed-pose wrench envelope and prescribed-load reference."""
from dataclasses import asdict, dataclass
import hashlib
import json
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .articulated_physics import (
    articulated_joint, check_articulated_realization, evaluate_articulated_assembly,
    reaction_mask, verify_articulated_equilibrium,
)
from .physics import skew

PROFILE = 'finite_wrench_v1'


@dataclass(frozen=True)
class AppliedLoad:
    body: int
    point_m: tuple
    direction: tuple
    force_n: float


def validate_capacity(family, capacity):
    if not capacity.get('provenance') or capacity.get('uncertainty') not in {'MEASURED_INTERVAL', 'SYNTHETIC'}:
        raise ValueError('capacity provenance and uncertainty required')
    if family == 'hinge':
        lo, hi = capacity['holding_nm']
        if not np.isfinite((lo, hi)).all() or not lo <= 0 <= hi or lo == hi:
            raise ValueError('holding_nm must bracket zero and have nonzero width')
    elif family == 'stud':
        values = (capacity['pullout_n'], capacity['bend_nm'])
        if min(values) <= 0 or not np.isfinite(values).all():
            raise ValueError('positive finite pullout_n and bend_nm required')
    else:
        raise ValueError('unknown calibrated family')


def equilibrium(bodies, joints, contacts, body_contacts=(), *, capacities=None, load=None,
                gravity=9.81, time_limit_s=1.0, rigid=False):
    """Minimize the worst joint utilization under the nominated external load.

    The stud envelope is an inner polytope: max(0,-Fy)/P + (|Tx|+|Tz|)/B <= u.
    Hinge holding bounds may be asymmetric around zero. All nominal bounds
    scale by u. Ground and incidental contacts retain their unilateral cones.
    """
    tick = time.monotonic()
    capacities = {} if capacities is None else capacities
    if not capacities and load is None and not rigid:
        return verify_articulated_equilibrium(
            bodies, joints, contacts, body_contacts=body_contacts,
            gravity=gravity, time_limit_s=time_limit_s,
        )
    if not bodies or any(b.mass_kg is None or b.com_m is None for b in bodies):
        return {'status': 'UNKNOWN', 'reason': 'missing_mass_or_center_of_mass', 'solver_calls': 0}
    body_contacts = list(body_contacts)
    ground = [(c.body, None, c.point_m, np.eye(3), c.friction) for c in contacts]
    surfaces = ground + [(c.a, c.b, c.point_m, np.asarray(c.frame), c.friction) for c in body_contacts]
    offset = 6 * len(joints)
    n = offset + 3 * len(surfaces) + 1
    matrix = lil_matrix((6 * len(bodies), n))
    rhs = np.zeros(6 * len(bodies))
    for i, body in enumerate(bodies):
        rhs[6*i + 2] = body.mass_kg * gravity
    if load is not None:
        direction, point = np.asarray(load.direction, float), np.asarray(load.point_m, float)
        if (not 0 <= load.body < len(bodies) or direction.shape != (3,) or point.shape != (3,)
                or not np.isfinite([*direction, *point, load.force_n]).all()
                or not np.isclose(np.linalg.norm(direction), 1.) or load.force_n < 0):
            raise ValueError('load requires body index, SI point, unit direction and nonnegative N')
        k = 6 * load.body
        force = load.force_n * direction
        rhs[k:k+3] -= force
        rhs[k+3:k+6] -= np.cross(point - bodies[load.body].com_m, force)
    bounds = [(None, None)] * (n - 1) + [(0, None)]
    inequalities = []
    diagnoses = []

    def attach(body, k, point, rotation, sign, moment=False):
        row = 6 * body
        matrix[row:row+3, k:k+3] = sign * rotation
        matrix[row+3:row+6, k:k+3] = sign * skew(np.asarray(point) - bodies[body].com_m) @ rotation
        if moment:
            matrix[row+3:row+6, k+3:k+6] = sign * rotation

    def capacity_row(terms, scale, binding):
        # Normalize inequalities so the utilization column is -1.
        if scale == 0:
            bounds[next(iter(terms))] = (0., 0.)
        else:
            inequalities.append({**{i: v / scale for i, v in terms.items()}, n-1: -1.})
            diagnoses.append(binding)

    for j, joint in enumerate(joints):
        k = 6 * j
        rotation = np.asarray(joint.frame)
        attach(joint.a, k, joint.point_m, rotation, 1, True)
        attach(joint.b, k, joint.point_m, rotation, -1, True)
        if rigid:
            continue
        mask = reaction_mask(joint.kind)
        lo, hi = list(joint.lower), list(joint.upper)
        props = capacities.get(j)
        if props is not None:
            validate_capacity(joint.kind, props)
            if joint.kind == 'hinge':
                mask[4] = True
                lo[4], hi[4] = props['holding_nm']
            else:
                lo[1] = -props['pullout_n']
                for tension in (0., -1. / props['pullout_n']):
                    for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        capacity_row({k+1: tension, k+3: sx / props['bend_nm'],
                                      k+5: sz / props['bend_nm']}, 1., (j, 'stud_tension_bending'))
                lo[3] = lo[5] = -props['bend_nm']
                hi[3] = hi[5] = props['bend_nm']
        for axis in range(6):
            if not mask[axis]:
                bounds[k+axis] = (0., 0.)
                continue
            # An asymmetric interval may have a zero on just one side.
            for sign, cap in ((1, hi[axis]), (-1, -lo[axis])):
                if cap == 0:
                    old_lo, old_hi = bounds[k+axis]
                    bounds[k+axis] = (old_lo, 0.) if sign == 1 else (0., old_hi)
                else:
                    capacity_row({k+axis: sign}, cap, (j, f'axis_{axis}'))
    for s, (a, b, point, rotation, mu) in enumerate(surfaces):
        k = offset + 3 * s
        attach(a, k, point, rotation, 1)
        if b is not None:
            attach(b, k, point, rotation, -1)
        bounds[k+2] = (0., None)
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            inequalities.append({k: sx, k+1: sy, k+2: -mu})
            diagnoses.append(None)
    inequality = lil_matrix((len(inequalities), n))
    for i, values in enumerate(inequalities):
        for column, coefficient in values.items():
            inequality[i, column] = coefficient
    objective = np.zeros(n)
    objective[-1] = 1.
    torque_rows = np.tile([1., 1., 1., 100., 100., 100.], len(bodies))
    matrix = matrix.tocsr()
    inequality = inequality.tocsr()
    try:
        result = linprog(
            objective, A_ub=inequality, b_ub=np.zeros(len(inequalities)),
            A_eq=matrix.multiply(torque_rows[:, None]).tocsr(), b_eq=rhs * torque_rows,
            bounds=bounds, method='highs',
            options={'time_limit': time_limit_s, 'primal_feasibility_tolerance': 1e-9,
                     'dual_feasibility_tolerance': 1e-9},
        )
    except (ValueError, RuntimeError) as exc:
        return {'status': 'UNKNOWN', 'reason': 'solver_exception', 'message': str(exc), 'solver_calls': 1}
    receipt = {'solver_status': int(result.status), 'solver_message': result.message,
               'elapsed_seconds': time.monotonic() - tick, 'solver_calls': 1}
    if result.status != 0:
        return {**receipt, 'status': 'FAIL' if result.status == 2 else 'UNKNOWN',
                'reason': 'equilibrium_infeasible' if result.status == 2 else 'solver_not_decisive'}
    residual = (matrix @ result.x - rhs).reshape(-1, 6)
    force_error = float(np.abs(residual[:, :3]).max())
    torque_error = float(np.abs(residual[:, 3:]).max())
    slacks = inequality @ result.x
    violation = max(0., float(slacks.max(initial=0.)))
    u = float(result.x[-1])
    if force_error > 1e-7 or torque_error > 1e-9 or violation > 1e-7:
        status, reason = 'UNKNOWN', 'witness_residual_exceeds_tolerance'
    elif u > 1 + 1e-6:
        status, reason = 'FAIL', 'connector_capacity_exceeded'
    else:
        status, reason = 'PASS', 'fixed_pose_model_feasible'
    return {**receipt, 'status': status, 'reason': reason, 'minimum_capacity_multiplier': u,
            'dimensionless_margin': 1 - u, 'force_residual_n': force_error,
            'torque_residual_nm': torque_error, 'inequality_violation': violation,
            'joint_local_wrenches': result.x[:offset].reshape(-1, 6).tolist(),
            'active_joint_constraints': sorted({d for d, s in zip(diagnoses, slacks)
                                                 if d is not None and abs(s) < 1e-7 and u > 0})}


def sweep(model, unit_load, *, maximum_n, tolerance_n, **solve_options):
    """Bracket first infeasibility on a nonnegative load ray from feasible gravity."""
    from dataclasses import replace
    if not (np.isfinite([maximum_n, tolerance_n]).all() and 0 < tolerance_n < maximum_n):
        raise ValueError('expected 0 < tolerance_n < maximum_n')
    history = []

    def check(force_n):
        receipt = equilibrium(**model, load=replace(unit_load, force_n=force_n), **solve_options)
        history.append({'force_n': force_n, 'receipt': receipt})
        return receipt['status']

    initial = check(0.)
    if initial != 'PASS':
        return {'status': initial, 'bracket_n': None, 'reason': 'gravity_not_feasible', 'checks': history}
    lo, hi = 0., maximum_n
    top = check(hi)
    if top != 'FAIL':
        return {'status': 'LOWER_BOUND' if top == 'PASS' else 'UNKNOWN',
                'bracket_n': [hi if top == 'PASS' else lo, None], 'checks': history}
    while hi - lo > tolerance_n:
        middle = (hi + lo) / 2
        verdict = check(middle)
        if verdict == 'UNKNOWN':
            return {'status': 'UNKNOWN', 'bracket_n': [lo, hi], 'checks': history}
        if verdict == 'PASS':
            lo = middle
        else:
            hi = middle
    failure = next(r['receipt']['reason'] for r in reversed(history) if r['force_n'] == hi)
    return {'status': 'BRACKETED', 'bracket_n': [lo, hi], 'tolerance_n': tolerance_n,
            'failure_reason': failure, 'checks': history}


def select_capacities(graph, entries, policy):
    if policy not in {'legacy', 'unknown'}:
        raise ValueError('expected explicit legacy or unknown fallback')
    table = {}
    # Exact part IDs, connector indices and BrickNet pose parameter.
    for row in entries:
        family = row['family']
        ends = tuple(tuple(int(x) for x in end) for end in row['ends'])
        if len(ends) != 2 or any(len(e) != 2 or min(e) < 0 for e in ends):
            raise ValueError('capacity requires two exact part/connector pairs')
        if family == 'hinge':
            flip = row['flip']
            if type(flip) is not bool or not np.isfinite(row['angle_deg']):
                raise ValueError('hinge capacity requires a declared angle and flip')
            # Asymmetric torque is defined on edge endpoint a in its local
            # connector frame. Reversing an edge can invert the free axis.
            key = family, ends, float(row['angle_deg']), flip
        else:
            key = family, tuple(sorted(ends)), 0., False
        validate_capacity(family, row)
        if key in table:
            raise ValueError('duplicate capacity row')
        table[key] = row
    capacities, coverage = {}, []
    for j, edge in enumerate(graph.edges):
        family = str(edge['family'])
        if family not in {'stud', 'hinge'}:
            coverage.append({'edge': j, 'family': family, 'source': 'LEGACY_PASSIVE'})
            continue
        a, b = int(edge['a']), int(edge['b'])
        ends = ((graph.part_ids[a], int(edge['a_conn'])), (graph.part_ids[b], int(edge['b_conn'])))
        key = ((family, ends, float(edge['yaw']), bool(edge['flip'])) if family == 'hinge'
               else (family, tuple(sorted(ends)), 0., False))
        row = table.get(key)
        if row is None:
            coverage.append({'edge': j, 'family': family, 'source': policy.upper()})
        else:
            capacities[j] = row
            coverage.append({'edge': j, 'family': family, 'source': row['provenance'],
                             'uncertainty': row['uncertainty']})
    return capacities, coverage


def connection_loads(graph, joints, result):
    """Signed solver reactions on joint.a, expressed in that connector's frame."""
    from bricknet import load_catalog, load_connector_list
    wrenches = result.get('joint_local_wrenches', result.get('witness', {}).get('joint_local_wrenches'))
    if wrenches is None or result['status'] not in {'PASS', 'FAIL'}:
        return []
    stems, connectors = load_catalog().id_to_stem, load_connector_list()
    rows = []
    for edge, joint, wrench in zip(graph.edges, joints, wrenches, strict=True):
        ends = []
        for side in ('a', 'b'):
            node = int(edge[side])
            pid = graph.part_ids[node]
            slot = int(edge[side+'_conn'])
            kind, sub = connectors[pid][slot][:2]
            ends.append(dict(node=node, part=stems[pid], connector=slot, kind=kind, subtype=sub))
        fx, fy, fz, tx, ty, tz = wrench
        rows.append(dict(edge=len(rows), family=str(edge['family']), law=joint.kind, ends=ends,
                         reaction_on_node=joint.a, force_local_n=[fx,fy,fz], moment_local_nm=[tx,ty,tz],
                         axial_force_n=fy, shear_force_n=float(np.hypot(fx,fz)),
                         twist_moment_nm=ty, bending_moment_nm=float(np.hypot(tx,tz))))
    return rows


def evaluate(graph, resources, profile, *, load=None, rigid=False):
    from .decisions import graph_payload
    from .physics_bricknet import prepare_assembly

    identity = {'graph': graph_payload(graph), 'profile': profile, 'load': None if load is None else asdict(load),
                'rigid': rigid}
    receipt = {'input_sha256': hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
               'mechanics_profile': profile['mechanics_profile'], 'solver_status': 'NOT_RUN'}
    if profile['mechanics_profile'] == 'articulated_ideal_v1' and load is None and not rigid:
        result = evaluate_articulated_assembly(graph, resources, profile)
        physics = result.get('physics', {})
        solver = physics.get('connector_load', {}).get(
            'solver_status', physics.get('equilibrium', {}).get('solver_status', 'NOT_RUN'))
        return {**receipt, **result, 'solver_status': solver}
    if profile['mechanics_profile'] != PROFILE:
        raise ValueError('unknown mechanics profile')
    model, prepared = prepare_assembly(
        graph, resources, profile, joint_builder=articulated_joint,
        realization_checker=check_articulated_realization,
    )
    receipt.update(prepared)
    if model is None:
        return receipt
    capacities, coverage = select_capacities(graph, profile['capacities'], profile['missing_stud_hinge'])
    receipt['connector_properties'] = coverage
    if any(c['source'] == 'UNKNOWN' for c in coverage) and not rigid:
        return {**receipt, 'status': 'UNKNOWN', 'reason': 'missing_exact_connector_capacity'}
    result = equilibrium(**model, capacities=capacities, load=load, rigid=rigid,
                         gravity=profile['gravity_m_s2'], time_limit_s=profile['per_solve_time_limit_s'])
    if profile.get('report_connection_loads'):
        receipt['connection_loads'] = connection_loads(graph, model['joints'], result)
    return {**receipt, 'status': result['status'], 'reason': result['reason'], 'physics': result,
            'solver_status': result.get('solver_status', result.get('equilibrium', {}).get('solver_status', 'NOT_RUN'))}

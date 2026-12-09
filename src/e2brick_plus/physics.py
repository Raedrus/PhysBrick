"""Fixed-pose equilibrium with unilateral ground contacts and finite stud wrenches.

All quantities are SI. This checks feasibility under the supplied rigid-body
model, not restoring stability, assembly motion or calibrated real-LEGO loads.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Body:
    mass_kg: float | None
    com_m: tuple | None
    property_source: str = 'DECLARED_ANALYTICAL_FIXTURE'


@dataclass(frozen=True)
class GroundContact:
    body: int
    point_m: tuple
    friction: float = 0.5


@dataclass(frozen=True)
class BodyContact:
    a: int
    b: int
    point_m: tuple
    frame: tuple  # local +Z is the separating normal force on body a
    friction: float = 0.5


@dataclass(frozen=True)
class Joint:
    a: int
    b: int
    point_m: tuple
    frame: tuple  # orthonormal 3x3 local-to-world rotation
    lower: tuple | None  # Fx,Fy,Fz in N, Tx,Ty,Tz in Nm
    upper: tuple | None
    kind: str = 'stud'
    name: str = ''


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _unknown(reason, start, **details):
    return {'status': 'UNKNOWN', 'reason': reason,
            'equilibrium': {'status': 'UNKNOWN'}, 'connector_load': {'status': 'UNKNOWN'},
            'elapsed_seconds': time.monotonic()-start, **details}


def verify_equilibrium(bodies, joints, contacts, *, body_contacts=(), gravity=9.81, external_forces=None,
                       time_limit_s=1.0, force_tolerance_n=1e-7,
                       torque_tolerance_nm=1e-9, utilization_tolerance=1e-6, reaction_masks=None):
    """Ideal-joint equilibrium first, then minimum required capacity multiplier.

    For fixed gravity, minimize u >= 0 with lo*u <= joint_wrench <= hi*u.
    u<=1 is equivalent to nominal finite-capacity feasibility for the convex
    componentwise wrench box. A u>1 witness is explicitly a relaxed witness.
    Ground friction uses |Fx|+|Fy| <= mu*Fz (an inner friction pyramid).
    """
    start = time.monotonic()
    n = len(bodies)
    if time_limit_s <= 0:
        return _unknown('no_solver_time_budget', start, solver_started=False)
    if n == 0 or not np.isfinite(gravity) or gravity <= 0:
        return _unknown('invalid_body_or_gravity_input', start)
    for i, body in enumerate(bodies):
        if body.mass_kg is None or body.com_m is None:
            return _unknown('missing_mass_or_center_of_mass', start, body=i)
        if (not np.isfinite(body.mass_kg) or body.mass_kg <= 0
                or np.asarray(body.com_m).shape != (3,) or not np.isfinite(body.com_m).all()):
            return _unknown('invalid_mass_or_center_of_mass', start, body=i)
    for i, joint in enumerate(joints):
        if joint.kind != 'stud':
            return _unknown('unsupported_connector_mechanics', start, joint=i, kind=joint.kind)
        if joint.lower is None or joint.upper is None:
            return _unknown('missing_connector_capacity', start, joint=i)
        rot = np.asarray(joint.frame, float)
        lo, hi = np.asarray(joint.lower, float), np.asarray(joint.upper, float)
        if (joint.a == joint.b or min(joint.a, joint.b) < 0 or max(joint.a, joint.b) >= n
                or np.asarray(joint.point_m).shape != (3,) or not np.isfinite(joint.point_m).all()
                or rot.shape != (3, 3) or not np.isfinite(rot).all()
                or not np.allclose(rot.T@rot, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(rot), 1, atol=1e-8)
                or lo.shape != (6,) or hi.shape != (6,)
                or not np.isfinite(lo).all() or not np.isfinite(hi).all()
                or (lo > 0).any() or (hi < 0).any() or (lo > hi).any()):
            return _unknown('invalid_connector_input', start, joint=i)
    for i, contact in enumerate(contacts):
        if (not 0 <= contact.body < n or np.asarray(contact.point_m).shape != (3,)
                or not np.isfinite(contact.point_m).all() or abs(contact.point_m[2]) > 1e-8
                or not np.isfinite(contact.friction) or contact.friction < 0):
            return _unknown('invalid_ground_contact', start, contact=i)
    # Optional kinematic reaction spaces are used by the named Stage 6 wrapper.
    # None retains the historical rigid-stud numerical contract exactly.
    if reaction_masks is not None:
        reaction_masks = np.asarray(reaction_masks)
        if reaction_masks.dtype != np.bool_ or reaction_masks.shape != (len(joints), 6):
            return _unknown('invalid_kinematic_reaction_masks', start)
    for i, contact in enumerate(body_contacts):
        R = np.asarray(contact.frame)
        if (contact.a == contact.b or min(contact.a, contact.b) < 0 or max(contact.a, contact.b) >= n
                or np.asarray(contact.point_m).shape != (3,) or not np.isfinite(contact.point_m).all()
                or R.shape != (3,3) or not np.isfinite(R).all()
                or not np.allclose(R.T@R, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-8)
                or not np.isfinite(contact.friction) or contact.friction < 0):
            return _unknown('invalid_body_contact', start, contact=i)
    external = np.zeros((n, 3)) if external_forces is None else np.asarray(external_forces, float)
    if external.shape != (n, 3) or not np.isfinite(external).all():
        return _unknown('invalid_external_forces', start)
    surface_contacts = [(c.body, None, c.point_m, np.eye(3), c.friction) for c in contacts]
    surface_contacts += [(c.a, c.b, c.point_m, np.asarray(c.frame), c.friction) for c in body_contacts]
    nv = 6*len(joints)+3*len(surface_contacts)
    A = np.zeros((6*n, nv))
    b = np.zeros(6*n)
    for i, body in enumerate(bodies):
        b[6*i:6*i+3] = -external[i]+[0, 0, body.mass_kg*gravity]
    bounds = [(None, None)]*nv
    if reaction_masks is not None:
        for j, mask in enumerate(reaction_masks):
            for k, allowed in enumerate(mask):
                if not allowed:
                    bounds[6*j+k] = (0., 0.)
    friction_rows = []
    for j, joint in enumerate(joints):
        R = np.asarray(joint.frame, float)
        for body_idx, sign in [(joint.a, 1), (joint.b, -1)]:
            A[6*body_idx:6*body_idx+3, 6*j:6*j+3] = sign*R
            lever = np.asarray(joint.point_m)-np.asarray(bodies[body_idx].com_m)
            A[6*body_idx+3:6*body_idx+6, 6*j:6*j+3] = sign*skew(lever)@R
            A[6*body_idx+3:6*body_idx+6, 6*j+3:6*j+6] = sign*R
    offset = 6*len(joints)
    for j, (a, other, point, R, friction) in enumerate(surface_contacts):
        k = offset+3*j
        for i, sign in [(a, 1)]+([] if other is None else [(other, -1)]):
            A[6*i:6*i+3, k:k+3] = sign*R
            A[6*i+3:6*i+6, k:k+3] = sign*skew(np.asarray(point)-np.asarray(bodies[i].com_m))@R
        bounds[k+2] = (0, None)
        for sx, sy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            row = np.zeros(nv)
            row[k:k+3] = [sx, sy, -friction]
            friction_rows.append(row)
    if not contacts:
        net_load = external.sum(axis=0)-np.array([0.,0.,sum(body.mass_kg for body in bodies)*gravity])
        if np.linalg.norm(net_load) <= force_tolerance_n:
            return _unknown('balanced_external_loading_without_ground_not_qualified',start)
        return {'status': 'FAIL', 'reason': 'no_external_support_under_gravity',
                'equilibrium': {'status': 'FAIL', 'certificate': 'Nonzero net external load cannot be balanced by internal wrenches.',
                                'net_external_load_n':net_load.tolist()},
                'connector_load': {'status': 'NOT_RUN'}, 'elapsed_seconds': time.monotonic()-start}
    F0 = max(sum(body.mass_kg for body in bodies)*gravity, 1e-3)
    L0 = max(max(np.linalg.norm(np.asarray(body.com_m)-bodies[0].com_m) for body in bodies), .01)
    scales = np.tile([F0]*3+[F0*L0]*3, n)
    options = {'time_limit': float(time_limit_s), 'primal_feasibility_tolerance': 1e-9,
               'dual_feasibility_tolerance': 1e-9}
    U = np.asarray(friction_rows) if friction_rows else np.zeros((0, nv))
    # Nondimensionalize variables as well as equilibrium rows. In particular,
    # force (N) and moment (Nm) columns should have comparable numerical scale.
    physical_variable_scales = np.r_[np.tile([F0]*3+[F0*L0]*3,len(joints)),
                                     np.full(3*len(surface_contacts),F0)]

    def solve(objective, eq, inequalities, variable_bounds):
        tick = time.monotonic()
        variable_scales = physical_variable_scales if len(objective)==nv else np.r_[physical_variable_scales,1.]
        coefficients = inequalities*variable_scales
        if len(coefficients):
            coefficients = coefficients/np.maximum(np.abs(coefficients).max(axis=1),1e-30)[:,None]
        scaled_bounds=[(None if lo is None else lo/s,None if hi is None else hi/s)
                       for (lo,hi),s in zip(variable_bounds,variable_scales)]
        result = linprog(objective*variable_scales, A_eq=eq*variable_scales/scales[:, None], b_eq=b/scales,
                         A_ub=coefficients if len(inequalities) else None,
                         b_ub=np.zeros(len(inequalities)) if len(inequalities) else None,
                         bounds=scaled_bounds, method='highs', options=options)
        if result.status==0:
            result.x = result.x*variable_scales
        return result, time.monotonic()-tick

    try:
        ideal, ideal_time = solve(np.zeros(nv), A, U, bounds)
    except (ValueError, RuntimeError) as exc:
        return _unknown('solver_exception', start, message=str(exc))
    ideal_info = {'status': 'PASS' if ideal.status == 0 else 'FAIL' if ideal.status == 2 else 'UNKNOWN',
                  'solver_status': int(ideal.status), 'message': ideal.message, 'elapsed_seconds': ideal_time,
                  'scope': ('Rigid stud joints with capacity bounds relaxed; fixed supplied poses.' if reaction_masks is None
                            else 'Declared kinematic reaction spaces; capacity bounds relaxed; fixed supplied poses.')}
    if ideal.status not in (0, 2):
        return _unknown('ideal_solver_not_decisive', start, equilibrium=ideal_info)
    if ideal.status == 2:
        return {'status': 'FAIL', 'reason': 'equilibrium_infeasible', 'equilibrium': ideal_info,
                'connector_load': {'status': 'NOT_RUN'}, 'elapsed_seconds': time.monotonic()-start}
    eq = np.column_stack([A, np.zeros(6*n)])
    rows = [np.r_[row, 0.] for row in U]
    for j, joint in enumerate(joints):
        for k in range(6):
            upper = np.zeros(nv+1); upper[6*j+k] = 1; upper[-1] = -joint.upper[k]
            lower = np.zeros(nv+1); lower[6*j+k] = -1; lower[-1] = joint.lower[k]
            rows.extend([upper, lower])
    objective = np.zeros(nv+1); objective[-1] = 1
    try:
        finite, finite_time = solve(objective, eq, np.asarray(rows), bounds+[(0, None)])
    except (ValueError, RuntimeError) as exc:
        return _unknown('capacity_solver_exception', start, message=str(exc), equilibrium=ideal_info)
    if finite.status not in (0, 2):
        return _unknown('capacity_solver_not_decisive', start, equilibrium=ideal_info,
                        capacity_solver_status=int(finite.status), message=finite.message)
    if finite.status == 2:
        return {'status': 'FAIL', 'reason': 'required_reaction_forbidden_by_connector_model',
                'equilibrium': ideal_info, 'connector_load': {'status': 'FAIL', 'solver_status': 2},
                'elapsed_seconds': time.monotonic()-start}
    x, utilization = finite.x[:-1], float(finite.x[-1])
    residual = (A@x-b).reshape(n, 6)
    force_error = float(np.abs(residual[:, :3]).max())
    torque_error = float(np.abs(residual[:, 3:]).max())
    violation = max(0., float((np.asarray(rows)@finite.x).max()))
    if (force_error > force_tolerance_n or torque_error > torque_tolerance_nm or violation > 1e-7):
        return _unknown('witness_residual_exceeds_tolerance', start, equilibrium=ideal_info,
                        force_residual_n=force_error, torque_residual_nm=torque_error,
                        inequality_violation=violation)
    good = utilization <= 1+utilization_tolerance
    return {'status': 'PASS' if good else 'FAIL',
            'reason': 'fixed_pose_model_feasible' if good else 'connector_capacity_exceeded',
            'equilibrium': ideal_info,
            'connector_load': {'status': 'PASS' if good else 'FAIL',
                'minimum_capacity_multiplier': utilization, 'solver_status': int(finite.status),
                'elapsed_seconds': finite_time, 'witness_capacity_scale': utilization,
                'witness_is_nominally_feasible': good},
            'witness': {'joint_local_wrenches': x[:offset].reshape(-1,6).tolist(),
                'surface_local_forces_n': x[offset:].reshape(-1,3).tolist(),
                'ground_contact_count': len(contacts), 'body_contact_count': len(body_contacts),
                'force_residual_n': force_error, 'torque_residual_nm': torque_error,
                'inequality_violation': violation},
            'elapsed_seconds': time.monotonic()-start,
            'claim': 'Fixed-pose equilibrium and declared connector wrench-box feasibility; not restoring stability.'}

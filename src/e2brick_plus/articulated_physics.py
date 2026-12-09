"""Named passive-joint static profile; historical rigid-stud defaults stay intact.

Local wrench order is Fx,Fy,Fz,Tx,Ty,Tz. Connector Y is the hinge/axle axis
in the pinned BrickNet convention. Released degrees of freedom transmit no
reaction in this ideal frictionless profile. Capacities remain declared inputs.
"""
from dataclasses import replace

import numpy as np

from .backend import Check
from .physics import Joint, verify_equilibrium


def reaction_mask(kind, subtypes=None):
    mask = np.ones(6, bool)
    if kind in ('stud', 'fixed_oriented'):
        pass
    elif kind == 'hinge':
        mask[4] = False
    elif kind in ('ball', 'fixed_free_orientation'):
        mask[3:] = False
    elif kind == 'axle_keyed':
        mask[1] = False
    elif kind == 'axle_free':
        mask[[1, 4]] = False
    else:
        raise ValueError('unsupported joint law: '+kind)
    return mask


def verify_articulated_equilibrium(bodies, joints, contacts, *, body_contacts=(), **options):
    converted, masks = [], []
    for joint in joints:
        try:
            mask = reaction_mask(joint.kind)
        except ValueError:
            return {'status': 'UNKNOWN', 'reason': 'unsupported_joint_law', 'kind': joint.kind}
        if joint.lower is None or joint.upper is None:
            return {'status': 'UNKNOWN', 'reason': 'missing_connector_capacity'}
        lower, upper = np.asarray(joint.lower, float).copy(), np.asarray(joint.upper, float).copy()
        lower[~mask] = upper[~mask] = 0
        converted.append(replace(joint, kind='stud', lower=tuple(lower), upper=tuple(upper)))
        masks.append(mask)
    result = verify_equilibrium(bodies, converted, contacts, body_contacts=body_contacts,
        reaction_masks=np.asarray(masks, bool).reshape(-1, 6), **options)
    result.update(mechanics_profile='articulated_ideal_v1', joint_laws=[j.kind for j in joints],
        reaction_masks=np.asarray(masks, bool).reshape(-1, 6).tolist(),
        claim='Fixed-pose passive-joint equilibrium and finite declared capacities; no friction, detent, end-stop or hardware calibration.')
    return result


def check_articulated_realization(graph, mats, atol=1e-6):
    from bricknet.graph import _edge_matrix, _part_info, _FIXED_ORIENTED
    errors = []
    for index, edge in enumerate(graph.edges):
        a, b = int(edge['a']), int(edge['b'])
        ca = _part_info(graph.part_ids[a]).conns[int(edge['a_conn'])]
        if edge['family'] == 'fixed' and ca[1] not in _FIXED_ORIENTED:
            fa = mats[a]@_part_info(graph.part_ids[a]).frames[int(edge['a_conn'])]
            fb = mats[b]@_part_info(graph.part_ids[b]).frames[int(edge['b_conn'])]
            residual = float(np.abs(fa[:3, 3]-fb[:3, 3]).max())
        else:
            residual = float(np.abs(mats[a]@_edge_matrix(edge, graph.part_ids[a], graph.part_ids[b])-mats[b]).max())
        if residual > atol:
            errors.append({'edge': index, 'residual': residual})
    return Check('realization', 'FAIL' if errors else 'PASS', 'joint_frame_constraints' if not errors else 'inconsistent_joint_frames',
                 {'atol': atol, 'violations': errors, 'free_fixed_orientation_not_welded': True})


def articulated_joint(graph, edge, mats, shift, profile, index):
    from bricknet.graph import _part_info, _FIXED_ORIENTED
    from .physics_bricknet import LDRAW_TO_SI, LDU_M
    a, b = int(edge['a']), int(edge['b'])
    ac, bc = int(edge['a_conn']), int(edge['b_conn'])
    family = str(edge['family'])
    ia, ib = _part_info(graph.part_ids[a]), _part_info(graph.part_ids[b])
    if family == 'stud' and ia.conns[ac][0] != 'stud':
        a, b, ac, bc, ia, ib = b, a, bc, ac, ib, ia
    fa, fb = mats[a]@ia.frames[ac], mats[b]@ib.frames[bc]
    if family == 'stud':
        law, point = 'stud', fa[:3, 3]
        lower = [-profile['shear_n'], -profile['pullout_n'], -profile['shear_n'],
                 -profile['bend_nm'], -profile['twist_nm'], -profile['bend_nm']]
        upper = [profile['shear_n'], profile['compression_n'], profile['shear_n'],
                 profile['bend_nm'], profile['twist_nm'], profile['bend_nm']]
    else:
        point = (fa[:3, 3]+fb[:3, 3])/2
        if family == 'fixed':
            law = 'fixed_oriented' if ia.conns[ac][1] in _FIXED_ORIENTED else 'fixed_free_orientation'
        elif family == 'axle':
            law = 'axle_keyed' if {ia.conns[ac][1], ib.conns[bc][1]} == {'axle', 'cross'} else 'axle_free'
        else:
            law = family
        force = profile['articulated_force_capacity_n']
        moment = profile['articulated_moment_capacity_nm']
        if not np.isfinite([force, moment]).all() or min(force, moment) <= 0:
            raise ValueError('positive declared articulated capacities required')
        upper = [force]*3+[moment]*3
        lower = [-x for x in upper]
    mask = reaction_mask(law)
    lower = np.asarray(lower)*profile['strength_scale']
    upper = np.asarray(upper)*profile['strength_scale']
    lower[~mask] = upper[~mask] = 0
    frame = LDRAW_TO_SI@fa[:3, :3]
    return Joint(a, b, tuple(LDRAW_TO_SI@point*LDU_M+shift), tuple(map(tuple, frame)),
                 tuple(lower), tuple(upper), kind=law, name=str(index))


def evaluate_articulated_assembly(graph, resources, profile):
    from .physics_bricknet import prepare_assembly
    if profile.get('mechanics_profile') != 'articulated_ideal_v1':
        return {'status': 'UNKNOWN', 'reason': 'explicit_articulated_profile_required'}
    model, prepared = prepare_assembly(graph, resources, profile,
        joint_builder=articulated_joint, realization_checker=check_articulated_realization)
    if model is None:
        return prepared
    result = verify_articulated_equilibrium(**model, gravity=profile['gravity_m_s2'], time_limit_s=profile['per_solve_time_limit_s'])
    return {**prepared, 'status': result['status'], 'reason': result['reason'], 'physics': result,
        'parameter_source': 'DECLARED_UNCALIBRATED_PASSIVE_JOINT_PROFILE',
        'physical_claim': result['claim']}

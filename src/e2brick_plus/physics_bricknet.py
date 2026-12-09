"""BrickNet geometry adapter for the declared Stage 2 static model."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
from pathlib import Path

import bricknet
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from bricknet.data import load_connector_list, load_connectors

from .backend import check_collision, check_edge_realization, realize_graph, validate_graph
from .physics import Body, BodyContact, GroundContact, Joint, verify_equilibrium
from .mass_properties import load_part_centres, resolve_mass

LDU_M = .0004  # declared approximate physical scale from the LDraw specification
LDRAW_TO_SI = np.array([[1.,0,0], [0,0,1.], [0,-1.,0]])  # -Y up -> +Z up


SUPPORTED_CENTRES = frozenset({
    'GEOMETRY_ESTIMATE', 'CAD_INTERFACE_CHECKED', 'CAD_SURFACE_CHECKED', 'CAD_SOLID_CHECKED',
    'CAD_OCCUPANCY_CHECKED', 'CAD_SURFACE_EQUIVALENT', 'CAD_SYMMETRY_CHECKED', 'CATALOG_ASSEMBLY_COG', 'CAD_COMPONENT_CENTRES',
})


@lru_cache(maxsize=512)
def collider_geometry(path):
    path = Path(path)
    data = path.read_bytes()
    vertices = np.array([[float(x) for x in line.split()[1:4]]
                         for line in data.decode().splitlines() if line.startswith('v ')])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError('invalid collider vertices')
    return vertices, hashlib.sha256(data).hexdigest()


def contact_frame(normal):
    normal = np.asarray(normal, float)
    normal = normal/np.linalg.norm(normal)
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    tangent = np.cross(axis, normal); tangent /= np.linalg.norm(tangent)
    return np.column_stack([tangent, np.cross(normal, tangent), normal])


def support_vertices(points, tolerance_m):
    points = points[np.abs(points[:,2]) <= tolerance_m]
    points = np.unique(np.round(points, 12), axis=0)
    if len(points) > 2:
        try:
            points = points[ConvexHull(points[:,:2]).vertices]
        except QhullError:
            # Collinear supports keep just the extreme points along the longest axis.
            axis = int(np.argmax(np.ptp(points[:,:2], axis=0)))
            points = points[[np.argmin(points[:,axis]), np.argmax(points[:,axis])]]
    if len(points):
        points[:,2] = 0.
    return points


def _body_surface_contacts(graph, mats, world_vertices, seat_shift_m, profile):
    """Non-connected touching hulls contribute unilateral frictional point forces.

    Penetration beyond the tight contact tolerance is UNKNOWN even if the
    more permissive BrickNet collision allowance accepts that pair.
    """
    import pybullet as bullet
    from bricknet import collision as kernel
    adjacent = {tuple(sorted([int(e['a']), int(e['b'])])) for e in graph.edges}
    contacts = []
    tolerance_ldu = profile['contact_tolerance_m']/LDU_M
    for a in range(len(graph.part_ids)):
        for b in range(a+1, len(graph.part_ids)):
            if (a,b) in adjacent:
                continue
            va, vb = world_vertices[a], world_vertices[b]
            if np.any(va.min(0) > vb.max(0)+profile['contact_tolerance_m']) or np.any(vb.min(0) > va.max(0)+profile['contact_tolerance_m']):
                continue
            with kernel._LOCK:
                ba, bb = kernel._probe(graph.part_ids[a],0), kernel._probe(graph.part_ids[b],1)
                kernel._place(ba, kernel._pose(mats[a])); kernel._place(bb, kernel._pose(mats[b]))
                points = bullet.getClosestPoints(ba, bb, distance=tolerance_ldu+kernel._MARGIN_BIAS,
                                                 physicsClientId=kernel._client())
            seen = set()
            for row in points:
                gap = float(row[8])+kernel._MARGIN_BIAS
                if gap < -tolerance_ldu:
                    return None, {'reason':'unmodeled_nonconnector_penetration', 'parts':[a,b], 'penetration_ldu':-gap}
                if gap > tolerance_ldu:
                    continue
                point = LDRAW_TO_SI@((np.asarray(row[5])+row[6])/2)*LDU_M+seat_shift_m
                normal = LDRAW_TO_SI@np.asarray(row[7])
                key = tuple(np.round(np.r_[point,normal],10))
                if key not in seen:
                    seen.add(key)
                    contacts.append(BodyContact(a,b,tuple(point),tuple(map(tuple,contact_frame(normal))),profile['friction']))
    return contacts, None


def prepare_assembly(graph, resources, profile, *, joint_builder=None, realization_checker=None):
    """Preserve geometry and return the supported physical model, or typed unknown."""
    resources = Path(resources)
    semantic = validate_graph(graph)
    info = {'connection':semantic.to_dict(), 'collision':{'status':'NOT_RUN'},
            'parameter_source':'DECLARED_UNCALIBRATED_ENGINEERING_PROFILE',
            'physical_claim':'Fixed-pose model feasibility; not real-LEGO certification.'}
    try:
        positive = ['max_parts','contact_tolerance_m','gravity_m_s2','per_solve_time_limit_s',
                    'strength_scale','effective_density_kg_m3']
        nonnegative = ['friction','shear_n','pullout_n','compression_n','bend_nm','twist_nm']
        if any(not np.isfinite(profile[k]) or profile[k] <= 0 for k in positive):
            raise ValueError('positive finite profile values required')
        if any(not np.isfinite(profile[k]) or profile[k] < 0 for k in nonnegative):
            raise ValueError('nonnegative finite profile values required')
        if profile['mass_mode'] not in {'catalog_only','catalog_then_aabb'}:
            raise ValueError('unknown mass mode')
        if profile.get('ground_seating_mode','seat_lowest_vertex') not in {'seat_lowest_vertex','maintain_world_floor'}:
            raise ValueError('unknown ground seating mode')
        if not Path(profile['mass_registry']).is_file():
            raise ValueError('mass registry unavailable')
    except (KeyError,TypeError,ValueError) as exc:
        return None,{**info,'status':'UNKNOWN','reason':'invalid_physical_profile','message':str(exc)}
    centres = None
    if 'com_registry' in profile:
        try:
            centres = load_part_centres(profile['com_registry'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, {**info, 'status':'UNKNOWN', 'reason':'invalid_com_registry', 'message':str(exc)}
        info['com_registry_sha256'] = centres[3]
    if semantic.status != 'PASS':
        return None, {**info, 'status':'NOT_RUN', 'reason':'connection_invalid'}
    if len(graph.part_ids) > profile['max_parts']:
        return None, {**info, 'status':'UNKNOWN', 'reason':'part_budget_exceeded'}
    pose, mats = realize_graph(graph); info['pose'] = pose.to_dict()
    if pose.status != 'PASS':
        return None, {**info, 'status':'UNKNOWN', 'reason':pose.reason}
    collision = check_collision(graph.part_ids, mats, resources); info['collision'] = collision.to_dict()
    if collision.status != 'PASS':
        return None, {**info, 'status':'NOT_RUN' if collision.status=='FAIL' else 'UNKNOWN', 'reason':'collision_not_pass'}
    kinds = sorted(set(graph.edges['family'].tolist())-{'stud'})
    if kinds and joint_builder is None:
        return None, {**info, 'status':'UNKNOWN', 'reason':'unsupported_connector_mechanics', 'families':kinds}
    consistent = (check_edge_realization if realization_checker is None else realization_checker)(graph,mats)
    info['edge_realization'] = consistent.to_dict()
    if consistent.status != 'PASS':
        return None, {**info, 'status':'UNKNOWN', 'reason':'stored_edges_not_exactly_realized'}
    cat = bricknet.load_catalog()
    local_vertices, vertices, hashes = [], [], {}
    for i,pid in enumerate(graph.part_ids):
        stem = cat.id_to_stem[pid]
        path = resources/'cvx'/(stem+'.cvx.obj')
        try:
            local, digest = collider_geometry(str(path))
        except (OSError, ValueError) as exc:
            return None, {**info, 'status':'UNKNOWN', 'reason':'geometry_unavailable', 'message':str(exc)}
        hashes[stem] = digest
        local_vertices.append(local)
        vertices.append(((local@mats[i,:3,:3].T+mats[i,:3,3])@LDRAW_TO_SI.T)*LDU_M)
    lowest = min(v[:,2].min() for v in vertices)
    preserve_floor = profile.get('ground_seating_mode','seat_lowest_vertex')=='maintain_world_floor'
    if preserve_floor and lowest < -profile['contact_tolerance_m']:
        return None,{**info,'status':'FAIL','reason':'ground_plane_penetration',
                     'minimum_world_z_m':float(lowest),'equilibrium':{'status':'NOT_RUN'}}
    shift = np.zeros(3) if preserve_floor else np.array([0.,0.,-lowest])
    vertices = [v+shift for v in vertices]
    bodies, contacts, properties = [], [], []
    for i, local in enumerate(local_vertices):
        lo, hi = local.min(0), local.max(0)
        volume = float(np.prod((hi-lo)*LDU_M))
        pid = graph.part_ids[i]
        stem = cat.id_to_stem[pid]
        if centres is None:
            local_center = (lo+hi)/2
            com_source = 'ESTIMATED_LOCAL_COLLIDER_AABB_CENTER'
        else:
            stems, coords, statuses, _ = centres
            if pid >= len(stems) or stems[pid] != stem:
                return None, {**info,'status':'UNKNOWN','reason':'com_part_id_mismatch','stem':stem}
            if statuses[pid] == 'OUT_OF_SCOPE':
                return None, {**info,'status':'UNKNOWN','reason':'com_outside_dataset_scope','stem':stem}
            conditional = statuses[pid] == 'CAD_ASSEMBLY_EQUAL_DENSITY'
            if conditional and profile.get('allow_equal_density_assemblies') is not True:
                return None, {**info,'status':'UNKNOWN','reason':'com_requires_equal_density_assumption','stem':stem}
            if (not conditional and statuses[pid] not in SUPPORTED_CENTRES) or not np.isfinite(coords[pid]).all():
                return None, {**info,'status':'UNKNOWN','reason':'com_requires_review','stem':stem,
                              'com_catalog_status':str(statuses[pid])}
            local_center = coords[pid]
            com_source = str(statuses[pid])
        center = LDRAW_TO_SI@(mats[i,:3,:3]@local_center+mats[i,:3,3])*LDU_M+shift
        try:
            mass, source = resolve_mass(stem,volume,profile)
        except (OSError,KeyError,TypeError,ValueError) as exc:
            return None,{**info,'status':'UNKNOWN','reason':'mass_registry_error','message':str(exc)}
        properties.append({'part_index':i,'stem':stem,'mass_kg':mass,'mass_source':source,
                           'com_source':com_source,
                           'local_aabb_extent_m':((hi-lo)*LDU_M).tolist()})
        if profile.get('report_connection_loads'):
            properties[-1].update(local_com_ldu=local_center.tolist(), world_com_m=center.tolist())
        bodies.append(Body(mass,tuple(center),source['method']+('; '+com_source if centres is not None else '; COM_ESTIMATED_AABB_CENTER')))
        for point in support_vertices(vertices[i],profile['contact_tolerance_m']):
            contacts.append(GroundContact(i,tuple(point),profile['friction']))
    joints = []
    connectors, frames = load_connector_list(), load_connectors()
    for j, edge in enumerate(graph.edges):
        if joint_builder is not None:
            try:
                joints.append(joint_builder(graph, edge, mats, shift, profile, j))
            except (KeyError, ValueError, IndexError) as exc:
                return None, {**info, 'status':'UNKNOWN', 'reason':'joint_kinematic_model_unavailable', 'message':str(exc)}
            continue
        a,b = int(edge['a']),int(edge['b'])
        ac,bc = int(edge['a_conn']),int(edge['b_conn'])
        if connectors[graph.part_ids[a]][ac][0] != 'stud':
            a,b,ac,bc = b,a,bc,ac
        kind,sub,pol,idx,_ = connectors[graph.part_ids[a]][ac]
        if kind != 'stud':
            return None, {**info,'status':'UNKNOWN','reason':'stud_side_not_identified'}
        frame = mats[a]@frames[graph.part_ids[a]][(sub,pol)][idx]
        point = LDRAW_TO_SI@frame[:3,3]*LDU_M+shift
        R = LDRAW_TO_SI@frame[:3,:3]
        s = profile['strength_scale']
        lo = np.array([-profile['shear_n'],-profile['pullout_n'],-profile['shear_n'],
                       -profile['bend_nm'],-profile['twist_nm'],-profile['bend_nm']])*s
        hi = np.array([profile['shear_n'],profile['compression_n'],profile['shear_n'],
                       profile['bend_nm'],profile['twist_nm'],profile['bend_nm']])*s
        joints.append(Joint(a,b,tuple(point),tuple(map(tuple,R)),tuple(lo),tuple(hi),name=str(j)))
    body_contacts, error = _body_surface_contacts(graph,mats,vertices,shift,profile)
    if error:
        return None,{**info,'status':'UNKNOWN',**error}
    info.update({'status':'PREPARED','geometry_sha256':hashes,
                 'seating_shift_si_m':shift.tolist(),
                 'pose_change':'None; maintain declared world floor.' if preserve_floor else 'Global vertical translation only; no rotation or relaxation.',
                 'mass_model':profile['mass_mode'],'body_properties':properties,
                 'mass_registry_sha256':hashlib.sha256(Path(profile['mass_registry']).read_bytes()).hexdigest(),
                 'com_model':('Local collider AABB center, uncalibrated; not derived from reported mass.'
                              if centres is None else 'Uniform-density LDraw catalog in the part frame'),
                 'ground_contacts':len(contacts),'body_contacts':len(body_contacts),
                 'parts':len(bodies),'joints':len(joints)})
    return {'bodies':bodies,'joints':joints,'contacts':contacts,'body_contacts':body_contacts},info


def evaluate_assembly(graph, resources, profile):
    model, prepared = prepare_assembly(graph,resources,profile)
    if model is None:
        return prepared
    result = verify_equilibrium(**model, gravity=profile['gravity_m_s2'],time_limit_s=profile['per_solve_time_limit_s'])
    return {**prepared,'status':result['status'],'reason':result['reason'],'physics':result,
            'model':{key:[asdict(x) for x in values] for key,values in model.items()}}

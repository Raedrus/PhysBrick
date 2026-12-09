"""Apply a single proper world rotation before seating the first brick, retaining native feasibility checks."""
from dataclasses import replace
import numpy as np
import bricknet
from common import N
from e2brick_plus.backend import realize_graph,validate_graph,check_collision
from e2brick_plus.articulated_physics import check_articulated_realization
from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.decisions import seat_once
from e2brick_plus.physics_bricknet import collider_geometry

RES=N.RES

def geometry(tree,parent,shift,*,root_rotation=None):
    path=bricknet.tree_to_graph(tree)
    pose,mats=realize_graph(path)
    if mats is None:return None,shift,pose.reason
    if root_rotation is not None:
        rotation=np.asarray(root_rotation,dtype=float)
        if (rotation.shape!=(3,3) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8,rtol=0)
                or not np.isclose(np.linalg.det(rotation),1.,atol=1e-8,rtol=0)):
            raise ValueError('The starting orientation must be a proper rotation.')
        mats[:,:3,:]=rotation@mats[:,:3,:]
    if shift is None:
        seated,_=seat_once(replace(path,transforms=mats),RES)
        shift=seated.transforms[0,:3,3]-mats[0,:3,3]
    mats[:,:3,3]+=shift
    if parent is not None and not np.allclose(mats[:-1],parent.transforms,atol=1e-8,rtol=0):
        return None,shift,'installed_pose_changed'
    inferred=bricknet.parse_ldr(bricknet.graph_to_ldr(replace(path,transforms=mats)))
    if (inferred.part_ids!=path.part_ids or not np.allclose(inferred.transforms,mats,atol=1e-6,rtol=0)
        or not edge_keys(path)<=edge_keys(inferred) or (parent is not None and not edge_keys(parent)<=edge_keys(inferred))):
        return None,shift,'connector_reconstruction'
    g=replace(inferred,transforms=mats)
    for gate in (validate_graph(g),check_articulated_realization(g,mats)):
        if gate.status!='PASS':return None,shift,gate.reason
    for pid,m in zip(g.part_ids,mats):
        stem=bricknet.load_catalog().id_to_stem[pid]
        vertices,_=collider_geometry(str(RES/'cvx'/(stem+'.cvx.obj')))
        if (vertices@m[:3,:3].T+m[:3,3])[:,1].max()*.0004>1e-7:
            return None,shift,'ground_plane_penetration'
    collision=check_collision(g.part_ids,mats,RES)
    return (g,shift,'PASS') if collision.status=='PASS' else (None,shift,collision.reason)


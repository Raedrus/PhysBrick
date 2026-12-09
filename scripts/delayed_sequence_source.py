"""Get ordered native target programs on genuine untouched BrickNet release prefixes."""
from dataclasses import replace
from itertools import combinations

import numpy as np
from bricknet import load_catalog
from bricknet.core import Part
from bricknet.graph import _graph_from_arrays,_tree_edge_row
from bricknet.tree import parse_edge

from crossover_geometry import recipe,native_pose
from e2brick_plus.backend import realize_graph
from e2brick_plus.decisions import graph_payload,seat_once,subgraph
from e2brick_plus.interface_search import preserve_retained_edges
from e2brick_plus.next_model import realize_candidate
from e2brick_plus.prefix_program import source_order,target_program
from next_model_refinement_cases import RESOURCES
from register_operation_value import receipt
from run_operation_value import REALIZATION_ERRORS


def single_recipe(graph,pose_source,order,pending,target_ordinal,initial_n):
    order=[*order,pending]
    available=subgraph(pose_source,order)
    index=len(order)-1
    # No out-of-prefix contact is in the reduced graph. Prefer the actual
    # preceding target's stud link when the two release parts share one.
    def touches(edge,node):
        return node in (int(edge['a']),int(edge['b']))

    linked=[e for e in available.edges if touches(e,index) and touches(e,index-1)
            and str(e['family'])=='stud']
    if target_ordinal and linked:
        edges=available.edges[[not touches(e,index) or
            (touches(e,index-1) and str(e['family'])=='stud') for e in available.edges]]
        available=replace(available,edges=edges)
    program=target_program(available,range(len(order)),index,RESOURCES,maximum=1)
    item=realize_candidate(graph,program,0,initial_n,RESOURCES)
    if item.site is None or not np.allclose(item.endpoint.transforms[-1],pose_source.transforms[pending],atol=1e-4,rtol=0):
        raise ValueError('release target pose or typed site was not native')
    pid=item.endpoint.part_ids[-1]
    color=item.endpoint.colors[-1]
    parent,port=item.site
    edge=parse_edge(program.splitlines()[1],[Part(p,c) for p,c in zip(graph.part_ids,graph.colors)],
                    pid,load_catalog())
    if 'stud' not in program.splitlines()[1].split()[1:2]:
        raise ValueError('ordered pilot uses stud target links')
    r=_tree_edge_row(edge,parent,len(graph.part_ids),graph.part_ids[parent],pid)
    address=dict(kind='prefix',index=parent,port=port) if parent<initial_n else dict(
        kind='previous_target',index=parent-initial_n,port=port)
    assert address['kind']=='prefix' or address['index']<target_ordinal
    value=dict(definition=recipe(pid,r[3],edge.yaw,color),address=address,release_node=int(pending),
               pose=item.endpoint.transforms[-1].tolist(),program=program)
    return value,item.endpoint


def sources_for(row,arrays,catalog,profile,need_sequence):
    i=row['graph_index']
    ns=slice(*arrays['node_ptr'][i:i+2])
    es=slice(*arrays['edge_ptr'][i:i+2])
    ids=arrays['part_ids'][ns]
    if not 7<=len(ids)<=38 or any(int(x) not in catalog for x in ids):
        return 'CATALOG_OR_SIZE',None
    source=_graph_from_arrays(ids,arrays['colors'][ns],arrays['edge_kind'][es],arrays['edge_idx'][es],
                               arrays['edge_yaw'][es],arrays['edge_flip'][es],arrays['edge_rot'][es],None)
    try:
        _,poses=realize_graph(source)
        if poses is None:
            return 'UNREALIZABLE_SOURCE',None
        source,_=seat_once(replace(source,transforms=poses),RESOURCES)
        order=source_order(source,RESOURCES,0)
        parent=subgraph(source,order[:4])
        graph=preserve_retained_edges(parent,subgraph(source,order[:5]))
        checks=[receipt(g,profile) for g in (parent,graph)]
        if any(c['status']!='PASS' for c in checks):
            return 'PREFIX_NOT_PASS_'+'_'.join(c['status'] for c in checks),None
    except REALIZATION_ERRORS+ (OSError,):
        return 'GEOMETRY_ERROR',None
    archive=dict(graph_index=i,inventory=ids.tolist(),reference_order=order,
                 parent=graph_payload(parent),fork=graph_payload(graph),qualification=checks)
    if not need_sequence:
        # Constructed held-out panel has only observed-source qualification.
        return 'ELIGIBLE',dict(archive,sequence=None)
    proposals=[]
    window=order[5:17]
    for later in combinations(window,2):
        first,second=later
        dependent=any(str(e['family'])=='stud' and {first,second}=={int(e['a']),int(e['b'])}
                      for e in source.edges)
        proposals.append((not dependent,later))
    for _,(a,b) in sorted(proposals,key=lambda x:x[0]):
        try:
            f,g1=single_recipe(graph,source,order[:5],a,0,5)
            s,g2=single_recipe(g1,source,[*order[:5],a],b,1,5)
        except REALIZATION_ERRORS:
            continue
        acheck,bcheck=receipt(g1,profile),receipt(g2,profile)
        if acheck['status']==bcheck['status']=='PASS':
            return 'ELIGIBLE',dict(archive,sequence=[f,s],sequence_qualification=[acheck,bcheck],
                registered_dependency=s['address']['kind']=='previous_target')
    return 'NO_EXACT_RELEASE_SEQUENCE',None


def point(target,prefix_count):
    addr=target['address']
    return ((addr['index'] if addr['kind']=='prefix' else prefix_count+addr['index']),addr['port'])

"""Frozen native proposals for exact same-payload, same-cut contrastive pairs."""
from collections import defaultdict
from hashlib import sha256
from itertools import islice

import numpy as np
from bricknet import load_catalog
from bricknet.graph import _EDGE_DT, _make_tree_edge, _part_info

from experience_transfer_geometry import anchor_frame, query_state, typed
from next_model_refinement_cases import RESOURCES
from e2brick_plus.connector_learning import FAMILIES, mating_class
from e2brick_plus.decisions import subgraph
from e2brick_plus.interface_generation import exposed_ports
from e2brick_plus.physics_bricknet import collider_geometry

COMMON_STEMS=('3024','3023','3022','3069b','3005','3710','3020','4073','11477')


def order_hash(*parts):
    return sha256(':'.join(map(str,parts)).encode()).hexdigest()


def payload_library(stats,spec):
    """Use collider-supported part vocabulary observed in release TRAIN."""
    catalog=load_catalog()
    prior = stats['TRAIN']['registered_part_counts']
    ordered=sorted((int(k) for k in prior),key=lambda p:(-prior[str(p)],p))[:spec['part_pool_max']]
    pools=defaultdict(list)
    for pid in ordered:
        stem=catalog.id_to_stem[pid]
        path=RESOURCES/'cvx'/(stem+'.cvx.obj')
        if not path.is_file():
            continue
        vertices,_=collider_geometry(str(path))
        extent=np.ptp(vertices,axis=0)
        if max(extent)>spec['max_payload_extent_ldu']:
            continue
        seen=set()
        for flat,c in enumerate(_part_info(pid).conns):
            kind=tuple(None if x is None else str(x) for x in c[:3])
            if kind in seen:
                continue
            seen.add(kind)
            pools[kind].append(dict(part=pid,port=flat,type=list(kind),stem=stem,
                                    extent=extent.tolist(),frequency=prior[str(pid)]))
    return [dict(type=list(kind),payloads=entries) for kind,entries in sorted(pools.items(),key=lambda p:str(p[0]))]


def connection_payload(parent_graph,site,descriptor):
    parent,_=site
    child=descriptor['part']
    a, b=_part_info(parent_graph.part_ids[parent]).conns[site[1]],_part_info(child).conns[descriptor['port']]
    connection=mating_class(a,b)
    family=FAMILIES[connection]
    if connection==5 or family!=descriptor['family']:
        raise ValueError('unmated typed pair')
    row=np.zeros(1,dtype=_EDGE_DT)
    row['a'],row['a_conn'],row['b'],row['b_conn']=0,site[1],1,descriptor['port']
    row['family']=family
    angle=np.deg2rad(descriptor['yaw'])
    if family=='axle':
        row['rot'][0,0]=angle
    else:
        row['yaw']=angle
    edge=_make_tree_edge(row[0],0,1,True,(parent_graph.part_ids[parent],child))
    return dict(pid=child,color=descriptor['color'],edge=edge,parent_type=typed(parent_graph,site),
                child_port=descriptor['port'],family=family)


def distinct_sites(graph,goal,sites,n):
    origin=anchor_frame(graph,goal)[:3,3]
    order=sorted(sites,key=lambda s:(round(np.linalg.norm(anchor_frame(graph,s)[:3,3]-origin),6),s))
    wanted=[]
    for i in range(min(len(order),n)):
        wanted.append(order.pop(0 if i%3!=2 else -1))
    return wanted


def ordered_payloads(group,part_set,sid,cut,kind):
    common={stem:i for i,stem in enumerate(COMMON_STEMS)}
    representatives, varied=[],[]
    for x in group:
        if x['stem'] in common or x['part'] in part_set:
            representatives.append(x)
        else:
            varied.append(x)
    representatives.sort(key=lambda x:(x['part'] not in part_set,common.get(x['stem'],99),
                                       order_hash(sid,cut,kind,x['part'],x['port'])))
    varied.sort(key=lambda x:order_hash('child',sid,cut,kind,x['part'],x['port']))
    for i in range(max(len(representatives),len(varied))):
        if i<len(representatives):
            yield representatives[i]
        if i<len(varied):
            yield varied[i]


def plan(visible,library,spec):
    graph,protected,anchor=query_state(visible)
    if anchor.site is None:
        return dict(status=anchor.status,groups=[])
    goal=anchor.site
    family_id=visible['case']['group_id']
    sid=visible['case']['source_id']
    groups=[]
    for cut in range(min(spec['max_cut'],len(graph.part_ids)-protected)+1):
        base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
        if goal[0]>=len(base.part_ids):
            continue
        opened=exposed_ports(base)
        sites_by_type=defaultdict(list)
        for point in opened:
            if point!=goal:
                sites_by_type[typed(base,point)].append(point)
        pending=[]
        for kind,sites in sites_by_type.items():
            if len(sites)<2:
                continue
            sample=distinct_sites(base,goal,sites,spec['sites_per_group'])
            mating=[]
            a=_part_info(base.part_ids[sites[0][0]]).conns[sites[0][1]]
            for bucket in library:
                examples=bucket['payloads']
                if not examples:
                    continue
                b=examples[0]
                mate=mating_class(a,_part_info(b['part']).conns[b['port']])
                if mate<5:
                    mating.extend(dict(x,family=FAMILIES[mate]) for x in examples)
            if mating:
                pending.append((kind,sample,list(islice(ordered_payloads(mating,set(graph.part_ids),sid,cut,kind),
                                       spec['groups_per_cut']))))
        goal_type=typed(base,goal)
        pending.sort(key=lambda state:(state[0]!=goal_type,order_hash(family_id,cut,state[0])))
        cut_groups=[]
        diagnostic=0
        for j in range(spec['groups_per_cut']):
            for kind,sites,queue in pending:
                if j>=len(queue):
                    continue
                child=queue[j]
                choices=list(sites)
                if kind==goal_type and goal in opened and diagnostic<2:
                    choices.append(goal)
                    diagnostic+=1
                index=len(cut_groups)
                yaw=90*(int(order_hash('orientation',sid,cut,index),16)%4) if child['family'] in ('stud','axle','hinge') else 0
                color=int(graph.colors[int(order_hash(sid,cut,index),16)%len(graph.colors)])
                item=dict(part=child['part'],port=child['port'],color=color,yaw=yaw,
                          family=child['family'],child_type=child['type'],parent_type=list(kind))
                cut_groups.append(dict(id=f'{cut}_{index}',cut=cut,payload=item,sites=choices))
                if len(cut_groups)==spec['groups_per_cut']:
                    break
            if len(cut_groups)==spec['groups_per_cut']:
                break
        groups.extend(cut_groups)
    return dict(status='PLANNED' if groups else 'NO_TYPED_GROUP_WITH_TWO_SITES',groups=groups,goal=list(goal))

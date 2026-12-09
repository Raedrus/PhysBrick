"""Geometry-only planning of two-move delayed-consequence forks."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from bricknet import load_catalog
from bricknet.graph import _part_info

from contrastive_transfer_candidates import order_hash
from crossover_geometry import boxes, depth, local_solids, native_pose, part_vocabulary, recipe
from delayed_sequence_source import point
from executable_transfer_geometry import compile_candidate
from e2brick_plus.connector_learning import mating_class
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.interface_generation import exposed_ports
from experience_transfer_geometry import anchor_frame,typed
from run_operation_value import REALIZATION_ERRORS


def geometry(part,pose):
    return boxes(local_solids(part,pose,np.eye(4)))


def materialize(graph,part_def,protected,first_target_index):
    site=point(part_def,first_target_index)
    payload,pose=native_pose(graph,site,part_def['definition'])
    item=compile_candidate(graph,protected,site,0,payload)
    assert np.allclose(pose,item.endpoint.transforms[-1],atol=1e-6,rtol=0)
    return item


def visible_basis(graph,sequence,protected):
    result=[]
    current=graph
    N=len(graph.part_ids)
    for target in sequence:
        item=materialize(current,target,protected,N)
        pose=item.endpoint.transforms[-1]
        result.append(dict(target,pose=pose.tolist()))
        current=item.endpoint
    return result


def proposals(graph,lib,spec,sid):
    free=defaultdict(list)
    for site in exposed_ports(graph):
        conn=typed(graph,site)
        if conn[0] in ('stud','hole'):
            free[conn].append(site)
    planned=[]
    for kind,sites in sorted(free.items()):
        if len(sites)<2:
            continue
        ordered=sorted(sites,key=lambda s:order_hash('site',sid,s))[:spec['edit_site_limit']]
        node,port=ordered[0]
        parent=_part_info(graph.part_ids[node]).conns[port]
        for pid in lib:
            compatible=[k for k,c in enumerate(_part_info(pid).conns) if mating_class(parent,c)==0]
            if not compatible:
                continue
            chosen=compatible[0]
            yaw=90*(int(order_hash('orientation',sid,kind,pid),16)%4)
            definition=recipe(pid,chosen,yaw,15)
            alternatives=[]
            for p in ordered:
                _,pose=native_pose(graph,p,definition)
                alternatives.append(dict(site=p,definition=definition,pose=pose.tolist(),
                                         box=geometry(pid,pose)))
            planned.append(alternatives)
            if sum(1 for g in planned if typed(graph,g[0]['site'])==kind)>=spec['edit_parts_per_type']:
                break
    return planned


def sibling_pair_key(graph,a,b,sequence):
    """Sort edits in a common connector frame. Keep target order as the task."""
    address=sequence[0]['address']
    frame=anchor_frame(graph,(address['index'],address['port']))
    def key(body):
        K=np.linalg.solve(frame,np.array(body['pose']))
        return (body['definition']['part'],tuple(np.round(K[:3,:].ravel(),4)))
    return order_hash(tuple(sorted(key(e) for e in (a,b))),tuple(key(t) for t in sequence))


def add_pending(graph,site,part,yaw):
    parent=_part_info(graph.part_ids[site[0]]).conns[site[1]]
    mate=[i for i,c in enumerate(_part_info(part).conns) if mating_class(parent,c)==0]
    if not mate:
        return None
    return recipe(part,mate[0],yaw,15)


def manufactured(graph,lib,protected,spec,sid):
    cat=load_catalog()
    stems=cat.stem_to_id
    first_parts=[stems[s] for s in ('3024','3023b','3023','3022') if s in stems and stems[s] in lib]
    observed=[s for s in exposed_ports(graph) if typed(graph,s)[0]=='stud' and s[0]<protected]
    observed=sorted(observed,key=lambda s:order_hash('first-slot',sid,s))[:8]
    plans=[]
    for s in observed:
        for j,p in enumerate(first_parts[:3]):
            try:
                d=add_pending(graph,s,p,90*(int(order_hash(sid,s,j),16)%4))
                if d is None:
                    continue
                first=dict(definition=d,address=dict(kind='prefix',index=s[0],port=s[1]))
                item=materialize(graph,first,protected,len(graph.part_ids))
            except REALIZATION_ERRORS:
                continue
            slots=[n for n in exposed_ports(item.endpoint) if n[0]==len(graph.part_ids)
                   and typed(item.endpoint,n)[0]=='stud']
            for top in slots[:3]:
                for child in lib[:12]:
                    yaw=90*(int(order_hash('top-yaw',sid,s,top,child),16)%4)
                    data=add_pending(item.endpoint,top,child,yaw)
                    if data is None:
                        continue
                    second=dict(definition=data,address=dict(kind='previous_target',index=0,port=top[1]))
                    plans.append([first,second])
    ordered=sorted(plans,key=lambda s:order_hash('constructed-sequence',sid,str(s)))
    return ordered[:spec['constructed_variant_limit']]


def propose_pairs(graph,sequence,groups,source,scope):
    next_box,later_box=[geometry(t['definition']['part'],np.asarray(t['pose'])) for t in sequence]
    footprints=[geometry(p,np.asarray(K)) for p,K in zip(graph.part_ids,graph.transforms)]
    fixed={point(t,len(graph.part_ids)) for t in sequence if t['address']['kind']=='prefix'}
    guided,neutral=[],[]
    for same in groups:
        values=[]
        for e in same:
            site=tuple(e['site'])
            if site in fixed:
                continue
            first=depth(e['box'],next_box)
            last=depth(e['box'],later_box)
            others=max((depth(e['box'],box) for j,box in enumerate(footprints) if j!=site[0]),default=-100.)
            values.append((e,first,last,others))
        for pair in combinations(values,2):
            (a,a_next,a_last,a_now),(b,b_next,b_last,b_now)=pair
            guided_shape=a_next<=1. and b_next<=1. and ((a_last>1.)!=(b_last>1.))
            if scope=='constructed' and not guided_shape:
                continue
            if np.allclose(a['pose'],b['pose'],atol=1e-6,rtol=0):
                continue
            key=sibling_pair_key(graph,a,b,sequence)
            # A/B order is scrambled independently of later scores.
            edits=sorted((a,b),key=lambda e:order_hash('show',source,key,e['site']))
            clean=[{k:v for k,v in x.items() if k!='box'} for x in edits]
            neutral_key=order_hash('neutral',source,key)
            row=dict(edits=clean,sequence=sequence,id=key,scope=scope,
                     declared_dependency=sequence[1]['address']['kind']=='previous_target')
            if scope=='release':
                neutral.append((neutral_key,row))
            if guided_shape:
                score=(max(max(a_now,b_now)-1.,0.),
                       max(a_next,b_next),-max(a_last,b_last),min(a_last,b_last),neutral_key)
                guided.append((score,row))
    return guided,neutral


def source_plans(row,role,lib,spec):
    graph=graph_from_payload(row['fork'])
    P=len(row['parent']['part_ids'])
    sid=row['case']['source_id']
    groups=proposals(graph,lib,spec,sid)
    primary,neutral,extra=[],[],[]
    rejected=0
    if row['sequence'] is not None:
        seq=visible_basis(graph,row['sequence'],P)
        for x,y in zip(seq,row['sequence']):
            assert np.allclose(x['pose'],y['pose'],atol=spec['sequence']['paired_pose_atol'],rtol=0)
        primary,neutral=propose_pairs(graph,seq,groups,sid,'release')
    if role!='fresh_dev':
        for recipe_ in manufactured(graph,lib,P,spec,sid):
            try:
                seq=visible_basis(graph,recipe_,P)
            except REALIZATION_ERRORS:
                rejected+=1
                continue
            g,_=propose_pairs(graph,seq,groups,sid,'constructed')
            extra.extend(g)
    choices=[]
    seen=set()
    for name,examples,quota in [('neutral',neutral,spec['neutral_plans_per_source']),
            ('guided',primary,spec['guided_plans_per_source']),
            ('constructed_guided',extra,spec['constructed_plans_per_source'])]:
        counted=0
        patterns=set()
        for _,v in sorted(examples,key=lambda x:x[0]):
            key=v['id']
            pattern=(v['edits'][0]['definition']['part'], *tuple(t['definition']['part'] for t in v['sequence']))
            if key in seen or (name!='neutral' and pattern in patterns):
                continue
            seen.add(key)
            patterns.add(pattern)
            choices.append(dict(v,method=name))
            counted+=1
            if counted==quota:
                break
    return dict(source=sid,family=row['case']['group_id'],role=role,plans=choices,
                screened=dict(neutral=len(neutral),release_guided=len(primary),
                              manufactured_guided=len(extra),manufactured_realization_reject=rejected))

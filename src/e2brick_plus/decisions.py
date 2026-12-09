"""Stage 3 observed-prefix program proposals and separately computed labels.

The proposer sees the observed parent, caption, budget and an allowed TRAIN
program bank. A heldout target is accepted only by the outcome metric.
"""
from collections import Counter
from dataclasses import replace
import hashlib
import json
import re
from itertools import zip_longest

import bricknet
import numpy as np
from bricknet.core import Graph
from bricknet.graph import _components_from_edges
from bricknet.graph import _part_info

from .dataset import graph_fingerprint
from .physics_bricknet import collider_geometry,LDU_M


def subgraph(graph,nodes):
    nodes=tuple(int(x) for x in nodes);mapping={old:new for new,old in enumerate(nodes)}
    edges=graph.edges[[int(e['a']) in mapping and int(e['b']) in mapping for e in graph.edges]].copy()
    edges['a']=[mapping[int(x)] for x in edges['a']]
    edges['b']=[mapping[int(x)] for x in edges['b']]
    return Graph(tuple(graph.part_ids[x] for x in nodes),tuple(graph.colors[x] for x in nodes),
        None if graph.transforms is None else graph.transforms[list(nodes)].copy(),edges,
        _components_from_edges(len(nodes),edges['a'],edges['b']))


def seat_once(graph,resources):
    """Initialize one world floor; every later state retains this frame."""
    cat=bricknet.load_catalog();highest_y=[]
    for pid,mat in zip(graph.part_ids,graph.transforms):
        points,_=collider_geometry(str(resources/'cvx'/(cat.id_to_stem[pid]+'.cvx.obj')))
        highest_y.append(float((points@mat[:3,:3].T+mat[:3,3])[:,1].max()))
    mats=graph.transforms.copy();mats[:,1,3]-=max(highest_y)
    return replace(graph,transforms=mats),int(np.argmax(highest_y))


def connected_order(graph,root):
    seen={root};order=[root]
    while len(order)<len(graph.part_ids):
        neighbors={int(e['b']) for e in graph.edges if int(e['a']) in seen and int(e['b']) not in seen}
        neighbors|={int(e['a']) for e in graph.edges if int(e['b']) in seen and int(e['a']) not in seen}
        if not neighbors:break
        # Smaller world height first; ties use the observed source ordering.
        node=min(neighbors,key=lambda i:(-float(graph.transforms[i,1,3]),i))
        order.append(node);seen.add(node)
    return order


def inventory_jaccard(a,b):
    a,b=Counter(a),Counter(b)
    return sum((a&b).values())/max(1,sum((a|b).values()))


def group_sources(records,threshold=.8):
    """Conservative inventory-near groups for this cohort, not semantic families."""
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    links=[]
    for i in range(len(records)):
        for j in range(i):
            similarity=inventory_jaccard(records[i]['part_ids'],records[j]['part_ids'])
            if records[i]['registered_group']==records[j]['registered_group'] or similarity>=threshold:
                parent[find(i)]=find(j);links.append({'a':records[i]['source_id'],'b':records[j]['source_id'],'inventory_jaccard':similarity})
    clusters={}
    for i,r in enumerate(records):clusters.setdefault(find(i),[]).append(r['source_id'])
    groups={i:hashlib.sha256('\n'.join(sorted(v)).encode()).hexdigest() for i,v in clusters.items()}
    dev=set(sorted(groups.values())[:max(1,(len(groups)+4)//5)])
    assignment={r['source_id']:{'group_id':groups[find(i)],'pilot_split':'DEV' if groups[find(i)] in dev else 'TRAIN'}
                for i,r in enumerate(records)}
    return assignment,links


def graph_payload(graph):
    return {'part_ids':list(graph.part_ids),'colors':list(graph.colors),'transforms':None if graph.transforms is None else graph.transforms.tolist(),
        'edges':[{k:e[k].tolist() for k in graph.edges.dtype.names} for e in graph.edges],
        'components':[list(c) for c in graph.components]}


def graph_from_payload(data):
    from bricknet.graph import _EDGE_DT
    edges=np.zeros(len(data['edges']),dtype=_EDGE_DT)
    for i,row in enumerate(data['edges']):
        for key,value in row.items():edges[i][key]=value
    return Graph(tuple(data['part_ids']),tuple(data['colors']),None if data['transforms'] is None else np.asarray(data['transforms']),edges,
                 tuple(tuple(x) for x in data['components']))


def program_bank(sources):
    """Extract ordered multi-step motifs only from pilot TRAIN sources."""
    result=[]
    for source in sources:
        if source['pilot_split']!='TRAIN':continue
        graph=graph_from_payload(source['graph'])
        adjacency={i:set() for i in range(len(graph.part_ids))}
        for e in graph.edges:
            a,b=int(e['a']),int(e['b']);adjacency[a].add(b);adjacency[b].add(a)
        for anchor in adjacency:
            for child in sorted(adjacency[anchor]):
                options=[(anchor,child)]
                following=sorted(adjacency[child]-{anchor})
                if following:
                    options.append((anchor,child,following[0]))
                    more=sorted((adjacency[child]|adjacency[following[0]])-{anchor,child,following[0]})
                    if more:options.append((anchor,child,following[0],more[0]))
                for nodes in options:
                    motif=subgraph(graph,nodes)
                    mats=np.linalg.inv(motif.transforms[0])@motif.transforms
                    motif=replace(motif,transforms=mats)
                    signature=graph_fingerprint(motif)
                    edge=next(e for e in motif.edges if {int(e['a']),int(e['b'])}=={0,1})
                    ac=int(edge['a_conn'] if int(edge['a'])==0 else edge['b_conn'])
                    result.append({'program_id':signature,'source_id':source['source_id'],'group_id':source['group_id'],
                        'caption':source['caption'],'graph':graph_payload(motif),
                        'source_anchor_conn':ac,
                        'origin':'TRAIN_SOURCE_CONNECTOR_MOTIF','checked_program_status':'GEOMETRY_DERIVED_NOT_PRECERTIFIED'})
    return result


def tokens(text):return set(re.findall(r'[a-z0-9]+',text.lower()))


def apply_program(retained,program,anchor,anchor_conn=None):
    motif=graph_from_payload(program['graph'])
    if anchor_conn is None:
        if retained.part_ids[anchor]!=motif.part_ids[0]:raise ValueError('anchor identity mismatch')
        alignment=retained.transforms[anchor]
    else:
        source=_part_info(motif.part_ids[0]);query=_part_info(retained.part_ids[anchor])
        sc=program['source_anchor_conn']
        if source.conns[sc][:3]!=query.conns[anchor_conn][:3]:
            raise ValueError('anchor connector interface mismatch')
        alignment=retained.transforms[anchor]@query.frames[anchor_conn]@np.linalg.inv(source.frames[sc])
    mats=alignment@motif.transforms[1:]
    colors=tuple(retained.colors[anchor] if c==motif.colors[0] else c for c in motif.colors[1:])
    combined=Graph(retained.part_ids+motif.part_ids[1:],retained.colors+colors,
                   np.concatenate([retained.transforms,mats]),retained.edges,retained.components)
    # Infer all engagements, retaining all constraints rather than just a tree.
    graph=bricknet.parse_ldr(bricknet.graph_to_ldr(combined))
    if len(graph.components)!=1:
        raise ValueError('program did not preserve an attached connected assembly')
    n=len(retained.part_ids)
    if not np.allclose(graph.transforms[:n],retained.transforms,atol=1e-7,rtol=0):
        raise ValueError('retained poses changed')
    old=subgraph(graph,range(n))
    def edge_keys(g):
        return {(int(e['a']),int(e['a_conn']),int(e['b']),int(e['b_conn']),str(e['family'])) for e in g.edges}
    if not edge_keys(retained).issubset(edge_keys(old)):
        raise ValueError('retained connector constraints lost')
    return graph


def proposals(parent,caption,bank,query_group,*,limit=24,allow_rebuild=True,max_parts=32,caption_scores=None):
    """No target graph or future outcome is an argument to this function."""
    if limit<=0:return
    words=tokens(caption);buckets={}
    retained_options=[('continue',parent)]
    if allow_rebuild:
        for rollback in [1,2]:
            if len(parent.part_ids)<=rollback:continue
            retained=subgraph(parent,range(len(parent.part_ids)-rollback))
            if len(retained.components)==1:retained_options.append((f'rebuild_last_{rollback}',retained))
    for mode,retained in retained_options:
        for program in bank:
            if program['group_id']==query_group:continue
            motif=program['graph'];anchor_pid=motif['part_ids'][0]
            if len(retained.part_ids)+len(motif['part_ids'])-1>max_parts:continue
            score=(len(words&tokens(program['caption']))/max(1,len(words|tokens(program['caption'])))
                   if caption_scores is None else float(caption_scores[program['source_id']]))
            source_info=_part_info(anchor_pid);source_conn=source_info.conns[program['source_anchor_conn']]
            for anchor,pid in enumerate(retained.part_ids):
                occupied={int(e['a_conn']) for e in retained.edges if int(e['a'])==anchor}
                occupied|={int(e['b_conn']) for e in retained.edges if int(e['b'])==anchor}
                for ci,conn in enumerate(_part_info(pid).conns):
                    if ci in occupied or conn[:3]!=source_conn[:3]:continue
                    mechanism='single_part' if len(motif['part_ids'])==2 else ('program_reuse' if pid==anchor_pid else 'program_interface_transfer')
                    key=(mode,mechanism)
                    rank=(-score,-(len(motif['part_ids'])-1),program['program_id'],anchor,ci)
                    buckets.setdefault(key,[]).append((rank,mode,retained,program,anchor,ci,score,mechanism))
    for rows in buckets.values():rows.sort(key=lambda row:row[0])
    ordered=[buckets[k] for k in sorted(buckets,key=lambda k:(k[0]!='continue',k[1]=='single_part',k))]
    seen=set();emitted=0
    # Interleave proposal mechanisms and rebuild choices so the pilot exercises
    # novel interface transfer as well as a one-part control under one cap.
    for batch in zip_longest(*ordered):
      for item in batch:
        if item is None:continue
        _,mode,retained,program,anchor,ci,score,mechanism=item
        try:graph=apply_program(retained,program,anchor,ci)
        except (KeyError,ValueError,np.linalg.LinAlgError):continue
        digest=graph_fingerprint(graph)
        if digest in seen:continue
        seen.add(digest)
        yield {'mode':mode,'common_parent_sha256':graph_fingerprint(parent),
            'retained_parent_sha256':graph_fingerprint(retained),'retained_part_count':len(retained.part_ids),
            'program_id':program['program_id'],'program_source_id':program['source_id'],
            'program_group_id':program['group_id'],'anchor':anchor,'caption_jaccard':score,
            'anchor_connector':ci,'mechanism':mechanism,
            'added_part_count':len(graph.part_ids)-len(retained.part_ids),'graph':graph}
        emitted+=1
        if emitted>=limit:return


def target_quality(graph,target):
    """Label-only exact part/color/pose F1 in the observed parent's fixed frame."""
    used=set();matches=0
    for pid,color,pose in zip(graph.part_ids,graph.colors,graph.transforms):
        for i,(tp,tc,tm) in enumerate(zip(target.part_ids,target.colors,target.transforms)):
            if i not in used and pid==tp and color==tc and np.allclose(pose,tm,atol=1e-5,rtol=0):
                used.add(i);matches+=1;break
    precision=matches/max(1,len(graph.part_ids));recall=matches/max(1,len(target.part_ids))
    return {'matched_parts':matches,'precision':precision,'recall':recall,
            'f1':2*matches/max(1,len(graph.part_ids)+len(target.part_ids))}


def physical_event_label(checks,censored=False):
    statuses=[c.get('physics_status','UNKNOWN') for c in checks if c.get('physics_requested')]
    if 'FAIL' in statuses:return {'value':1,'mask':True,'meaning':'observed checker-conditioned future physical rejection'}
    observed=bool(statuses) and all(s=='PASS' for s in statuses) and not censored
    return {'value':0 if observed else None,'mask':observed,
            'meaning':'no future physical rejection observed across complete known checks' if observed else 'unknown or censored'}

"""Stage8 template composition retaining continuous parent poses at full precision.

The ordering and candidate rules remain the inherited program proposer. The
frozen Stage1–7 implementation is preserved in decisions.py.
"""
from dataclasses import replace
from itertools import zip_longest
import bricknet
from bricknet.core import Graph
from bricknet.graph import _part_info
import numpy as np
from .dataset import graph_fingerprint
from .decisions import graph_from_payload,subgraph,tokens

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
    stems=bricknet.load_catalog().id_to_stem
    lines=[]
    for pid,color,mat in zip(combined.part_ids,combined.colors,combined.transforms):
        values=' '.join(format(float(v),'.17g') for v in [*mat[:3,3],*mat[:3,:3].flat])
        lines.append(f'1 {color} {values} {stems[pid]}.dat')
    graph=bricknet.parse_ldr('\n'.join(lines)+'\n')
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
    return replace(graph,transforms=combined.transforms)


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



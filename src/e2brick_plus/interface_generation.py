"""Prefix-conditioned catalog/port composition without a source assembly template."""
from collections import defaultdict
from dataclasses import replace
import hashlib
from itertools import zip_longest

import bricknet
from bricknet.core import Graph
from bricknet.graph import _part_info, _edge_matrix, _EDGE_DT, _FIXED_ORIENTED
import numpy as np
from scipy.spatial.transform import Rotation

from .connector_learning import mating_class, FAMILIES
from .dataset import graph_fingerprint
from .decisions import subgraph


def exposed_ports(graph):
    occupied = {(int(e[k]), int(e[c])) for e in graph.edges for k,c in [('a','a_conn'),('b','b_conn')]}
    return [(node, port) for node,pid in enumerate(graph.part_ids)
            for port in range(len(_part_info(pid).conns)) if (node,port) not in occupied]


def pose_parameters(family, parent_conn, child_conn, key, sample=0, discrete=False):
    """Canonical pose plus reproducible non-quantized samples; not learned joint limits."""
    yaw, flip, rot = 0., False, np.zeros(3)
    if sample:
        shift = int(hashlib.sha256(key.encode()).hexdigest()[:12],16)/16**12
        u = (shift + sample*np.array([.6180339887498949,.4142135623730951,.7320508075688772])) % 1
        if family == 'stud': yaw = (sample%4)*np.pi/2
        elif family == 'hinge': yaw,flip = float((u[0]*2-1)*np.pi), bool(sample%2)
        elif family == 'axle':
            # Catalog axle connectors are line segments centered on their frames.
            span=max(0., max(float(parent_conn[4]),1.)+max(float(child_conn[4]),1.)-1.)
            yaw=float((u[1]*2-1)*span*.8);rot[0]=(u[0]*2-1)*np.pi;flip=bool(sample%2)
        elif family in ('ball','fixed'):
            if family != 'fixed' or parent_conn[1] not in _FIXED_ORIENTED:
                rot=(u*2-1)*np.pi/3
    if discrete:
        if family in ('stud','hinge'):yaw=float(np.round(yaw/(np.pi/12))*np.pi/12)
        if family == 'axle':yaw=float(np.round(yaw))
        rot=np.round(rot/(np.pi/12))*np.pi/12
    return yaw,flip,rot


def compose_attachment(parent, anchor, port, child_id, child_port, color, parameters):
    """Infer all incidental engagements and require the requested interface to exist."""
    ca,cb=_part_info(parent.part_ids[anchor]).conns[port],_part_info(child_id).conns[child_port]
    label=mating_class(ca,cb)
    if label==5:raise ValueError('incompatible port pair')
    family=FAMILIES[label];n=len(parent.part_ids)
    row=np.zeros(1,dtype=_EDGE_DT);row['a'],row['b'],row['a_conn'],row['b_conn']=anchor,n,port,child_port
    row['family']=family;row['yaw'],row['flip'],row['rot']=parameters
    canonical=(ca[0]=='stud' if family=='stud' else ca[1] in ('socket','cross','clip') if family=='axle' else ca[2]=='in')
    if not canonical:
        row['a'],row['b'],row['a_conn'],row['b_conn']=n,anchor,child_port,port
    relative=_edge_matrix(row[0],child_id if not canonical else parent.part_ids[anchor],parent.part_ids[anchor] if not canonical else child_id)
    child_pose=parent.transforms[anchor]@(relative if canonical else np.linalg.inv(relative))
    if family=='fixed' and ca[1] not in _FIXED_ORIENTED:
        frame=parent.transforms[anchor]@_part_info(parent.part_ids[anchor]).frames[port]
        local=np.eye(4);local[:3,:3]=Rotation.from_euler('xyz',parameters[2]).as_matrix()
        child_pose=frame@local@np.linalg.inv(frame)@child_pose
    combined=Graph(parent.part_ids+(child_id,),parent.colors+(color,),np.concatenate([parent.transforms,child_pose[None]]),parent.edges,())
    # The backend writer rounds poses to six decimals. Preserve full precision
    # here so continuous joints satisfy the existing 1e-6 realization tolerance.
    stems=bricknet.load_catalog().id_to_stem
    lines=[]
    for pid,col,mat in zip(combined.part_ids,combined.colors,combined.transforms):
        values=' '.join(format(float(v),'.17g') for v in [*mat[:3,3],*mat[:3,:3].flat])
        lines.append(f'1 {col} {values} {stems[pid]}.dat')
    graph=bricknet.parse_ldr('\n'.join(lines)+'\n')
    if graph.part_ids!=combined.part_ids or graph.colors!=combined.colors or not np.allclose(graph.transforms[:n],parent.transforms,atol=1e-7,rtol=0):
        raise ValueError('retained identity or frame changed')
    key=lambda e:frozenset([(int(e['a']),int(e['a_conn'])),(int(e['b']),int(e['b_conn']))])
    old={key(e) for e in parent.edges};new={key(e) for e in graph.edges}
    if not old.issubset(new) or frozenset([(anchor,port),(n,child_port)]) not in new or len(graph.components)!=1:
        raise ValueError('requested or retained engagement missing')
    return replace(graph,transforms=combined.transforms),family


class CatalogComposer:
    def __init__(self, catalog_rows, part_vectors, caption_vectors, config):
        self.rows=catalog_rows;self.vectors=np.asarray(part_vectors);self.captions=caption_vectors;self.config=config
        self.ids=np.asarray([r['part_id'] for r in catalog_rows]);self.compatible={};self.last_receipt={}
        self.colors={'black':0,'blue':1,'green':2,'red':4,'gray':7,'grey':7,'white':15,'yellow':14,'tan':19,'orange':25,'brown':6,'pink':13,'purple':22}

    def options(self, conn):
        key=tuple(conn[:3])
        if key not in self.compatible:
            result=[]
            for i,row in enumerate(self.rows):
                ports=[p for p,c in enumerate(_part_info(row['part_id']).conns) if mating_class(conn,c)<5]
                if ports:result.append((i,ports[:self.config['ports_per_part']]))
            self.compatible[key]=result
        return self.compatible[key]

    def propose(self,parent,caption,*,maximum=42,max_parts=32,discrete=False):
        from .decisions import tokens
        retained=[('continue',parent)]
        for rollback in (1,2):
            if len(parent.part_ids)>rollback:
                g=subgraph(parent,range(len(parent.part_ids)-rollback))
                if len(g.components)==1:retained.append((f'rebuild_last_{rollback}',g))
        similarity=self.vectors@np.asarray(self.captions[caption])
        buckets=defaultdict(list)
        for mode,g in retained:
            if len(g.part_ids)+1>max_parts:continue
            for node,port in exposed_ports(g):
                conn=_part_info(g.part_ids[node]).conns[port];family='stud' if conn[0] in ('stud','hole') else conn[0]
                world=g.transforms[node]@_part_info(g.part_ids[node]).frames[port]
                options=sorted(self.options(conn),key=lambda v:(-similarity[v[0]],int(self.ids[v[0]])))[:self.config['semantic_parts_per_port']]
                if options:buckets[(family,mode)].append((float(world[1,3]),node,port,g,mode,options))
        for rows in buckets.values():rows.sort(key=lambda r:(r[0],r[1],r[2]))
        ports=[r for batch in zip_longest(*(buckets[k] for k in sorted(buckets))) for r in batch if r is not None][:self.config['maximum_exposed_ports']]
        required=[code for word,code in self.colors.items() if word in tokens(caption)]
        pool=[];seen=set();attempts=0;errors=defaultdict(int)
        for rank in range(self.config['semantic_parts_per_port']):
          for record in ports:
            _,node,port,g,mode,options=record
            if rank>=len(options):continue
            ci,cports=options[rank];pid=int(self.ids[ci]);ca=_part_info(g.part_ids[node]).conns[port]
            for cp in cports:
              cb=_part_info(pid).conns[cp];family=FAMILIES[mating_class(ca,cb)]
              key=f'{graph_fingerprint(g)}:{node}:{port}:{pid}:{cp}:{self.config["seed"]}'
              for sample in range(self.config['pose_samples_per_interface']):
                attempts+=1
                if attempts>self.config['maximum_placement_build_attempts']:break
                pars=pose_parameters(family,ca,cb,key,sample,discrete)
                color=(required+[g.colors[node]])[(rank+sample)%max(1,len(required)+1)]
                try:graph,actual=compose_attachment(g,node,port,pid,cp,color,pars)
                except (ValueError,KeyError,np.linalg.LinAlgError) as exc:errors[str(exc)]+=1;continue
                digest=graph_fingerprint(graph)
                if digest in seen:continue
                seen.add(digest)
                pool.append({'mode':mode,'common_parent_sha256':graph_fingerprint(parent),'retained_parent_sha256':graph_fingerprint(g),
                    'retained_part_count':len(g.part_ids),'program_id':digest,'program_source_id':f'CATALOG_PART_{pid}','program_group_id':'CATALOG_INTERFACE',
                    'anchor':node,'anchor_connector':port,'caption_jaccard':float(similarity[ci]),'mechanism':'catalog_port_composition','added_part_count':1,'graph':graph,
                    'configuration':{'family':actual,'source':False,'offset':np.asarray(pars[2]).tolist(),'yaw':float(pars[0]),'flip':bool(pars[1]),'continuous':not discrete,'sample':sample},
                    'interface':{'part_id':pid,'child_port':cp,'parent_port':port,'pose_parameters':[float(pars[0]),bool(pars[1]),np.asarray(pars[2]).tolist()]}})
                if len(pool)>=maximum:break
              if len(pool)>=maximum or attempts>=self.config['maximum_placement_build_attempts']:break
            if len(pool)>=maximum or attempts>=self.config['maximum_placement_build_attempts']:break
          if len(pool)>=maximum or attempts>=self.config['maximum_placement_build_attempts']:break
        self.last_receipt={'exposed_ports_considered':len(ports),'placement_build_attempts':attempts,'returned':len(pool),'parse_errors':dict(errors),'part_ids':sorted({x['interface']['part_id'] for x in pool})}
        return pool


def mixed_pool(templates,catalog,maximum=84):
    result=[];seen=set()
    for pair in zip_longest(catalog,templates):
        for action in pair:
            if action is None:continue
            key=graph_fingerprint(action['graph'])
            if key not in seen:result.append(action);seen.add(key)
            if len(result)>=maximum:return result
    return result

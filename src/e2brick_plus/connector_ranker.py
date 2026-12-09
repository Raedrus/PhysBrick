"""Residual native candidate ranking from an explicitly grounded observed connector."""

from collections import namedtuple
import re

import bricknet
from bricknet.graph import _part_info
from bricknet.tree import id2i
import numpy as np
import torch
from torch import nn

from .interface_generation import exposed_ports
from .physics_bricknet import collider_geometry

REQUEST = re.compile(r'\b(?:stud\s+)?connector\s+(\d+)\s+of\s+observed\s+part\s+([a-z]+)\b',re.I)
DIRECTION = re.compile(r'\b(left|right)\b',re.I)
Grounding = namedtuple('Grounding','status site')
FEATURES = 18


def ground_request(graph, caption):
    directives=[]
    for clause in re.split(r'[.!?;\n]+',caption):
        for match in REQUEST.finditer(clause):
            port,part=match.groups()
            before,after=clause[:match.start()],clause[match.end():]
            verb=re.search(r'\b(keep|leave|reserve|preserve)\s+(?:(?:the|this|that)\s+)?$',before,re.I)
            clear=bool(re.match(r'\s+(?:clear|open|available|free|unoccupied)\b',after,re.I))
            later=bool(re.match(r'\s+for\s+later\b',after,re.I))
            negative=bool(verb and re.search(r"\b(?:do not|don't|never)\s*$",before[:verb.start()],re.I))
            is_reserve=bool(verb and not negative and (clear or (verb.group(1).lower()=='reserve' and later)))
            immediate=bool(re.search(r'\b(?:attach|mount|install|connect|insert|place|fit|use)\b',before,re.I))
            directions={v.lower() for v in DIRECTION.findall(clause)}
            directives.append(((id2i(part.lower()),int(port)),is_reserve,immediate,len(directions)>1))
    sites={v[0] for v in directives}
    if len(sites)!=1:
        if not sites and len({v.lower() for v in DIRECTION.findall(caption)})>1:
            return Grounding('AMBIGUOUS_DIRECTION',None)
        return Grounding('NO_EXPLICIT_CONNECTOR' if not sites else 'MULTIPLE_CONNECTORS',None)
    if any(v[3] for v in directives):
        return Grounding('AMBIGUOUS_DIRECTION',None)
    if any(v[2] and not v[1] for v in directives):
        return Grounding('MIXED_INTENT' if any(v[1] for v in directives) else 'IMMEDIATE_USE',None)
    if not all(v[1] for v in directives):
        return Grounding('UNKNOWN_RESERVATION_INTENT',None)
    n,p=next(iter(sites))
    if not 0<=n<len(graph.part_ids) or not 0<=p<len(_part_info(graph.part_ids[n]).conns):
        return Grounding('CONNECTOR_OUT_OF_RANGE',None)
    return Grounding('GROUNDED',(n,p))


def anchor_retained(graph,candidate,index):
    return all(
        index < len(g.part_ids) and g.part_ids[index]==graph.part_ids[index] and
        g.colors[index]==graph.colors[index] and
        np.array_equal(g.transforms[index],graph.transforms[index])
        for g in (candidate.base,candidate.endpoint)
    )


def connector_features(graph, candidate, request, resources):
    n,p=request.site
    connector=graph.transforms[n] @ _part_info(graph.part_ids[n]).frames[p]
    origin,basis=connector[:3,3],connector[:3,:3]
    catalog=bricknet.load_catalog()

    def geometry(current, ids):
        distances, near, directional=[],[],[]
        for j in ids:
            if j==n:
                continue
            path=resources/'cvx'/(catalog.id_to_stem[current.part_ids[j]]+'.cvx.obj')
            points,_=collider_geometry(str(path))
            transform=current.transforms[j]
            relative=(points @ transform[:3,:3].T + transform[:3,3] - origin) @ basis
            lo,hi=relative.min(axis=0),relative.max(axis=0)
            distance=np.linalg.norm(np.maximum(np.maximum(lo,-hi),0.))
            distances.append(distance)
            near.append(distance<20.)
            # Local-frame prism overlap, independently on both sides of the open port.
            lateral=bool((lo[[0,2]]<=10.).all() and (hi[[0,2]]>=-10.).all())
            directional.append((lateral and lo[1]<24. and hi[1]>0.,
                                lateral and lo[1]<0. and hi[1]>-24.))
        return [min(1.,min(distances,default=80.)/80),min(1.,sum(near)/4),
                float(any(q[0] for q in directional)),float(any(q[1] for q in directional))]

    states = graph,candidate.base,candidate.endpoint
    openness=[float(request.site in exposed_ports(value)) for value in states]
    start_geom=geometry(graph,range(len(graph.part_ids)))
    end_geom=geometry(candidate.endpoint,range(len(candidate.endpoint.part_ids)))
    new_geom=geometry(candidate.endpoint,range(len(candidate.base.part_ids),len(candidate.endpoint.part_ids)))
    vector=[*openness,*start_geom,*end_geom,*new_geom,float(candidate.cut),len(candidate.boundaries)/2,
            float(candidate.site==request.site)]
    assert len(vector)==FEATURES
    return np.asarray(vector,dtype=np.float32)


class CandidateResidual(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.layers=nn.Sequential(nn.LayerNorm(width+FEATURES),nn.Linear(width+FEATURES,24),
                                  nn.SiLU(),nn.Linear(24,1))

    def forward(self,features):
        return self.layers(features).squeeze(-1)

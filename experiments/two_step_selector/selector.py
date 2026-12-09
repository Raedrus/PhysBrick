"""Caption-conditioned placement and port rankers for role-free experience."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

import bricknet
import numpy as np
import torch
from bricknet.graph import _part_info
from torch import nn

from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.interface_generation import exposed_ports
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.thesis_physics import ROOT, thesis_profile

KINDS=('stud','hole','axle','hinge','ball','fixed')
PROFILE={**thesis_profile(),'ground_seating_mode':'maintain_world_floor'}
PROBE_LIMIT=16


def one(kind):
    return [float(kind==k) for k in KINDS]


def scale(v,unit=40):
    return np.tanh(np.asarray(v)/unit)


def describe(pid,color):
    cat=bricknet.load_catalog()
    return cat.code_to_color.get(color,str(color))+' '+cat.id_to_name[pid]


class Ranker(nn.Sequential):
    def __init__(self,dim,hidden):
        super().__init__(nn.Linear(dim,hidden[0]),nn.ReLU(),nn.Linear(hidden[0],hidden[1]),
                         nn.ReLU(),nn.Linear(hidden[1],1))


@dataclass
class Recipe:
    part: int
    color: int
    cp: int
    interface: tuple
    rel: np.ndarray
    sources: set
    hosts: set


def recipe_bank(rows,allowed):
    recipes={}
    for a,families in rows:
        if not families & allowed:continue
        host=a['host_part']; hp=a['host_port']
        local=np.linalg.solve(_part_info(host).frames[hp],a['child_in_host_frame'])
        tag=(a['part_id'],a['color'],a['child_port'],tuple(a['host_interface']),tuple(np.rint(local.flatten()*1e5).astype(int)))
        if tag not in recipes:
            recipes[tag]=Recipe(a['part_id'],a['color'],a['child_port'],tuple(a['host_interface']),local,set(),set())
        rec=recipes[tag];rec.sources.update(families & allowed);rec.hosts.add(host)
    return [recipes[k] for k in sorted(recipes,key=str)]


@lru_cache(8192)
def site_features(pid,port):
    info=_part_info(pid); c=info.conns[port]; f=info.frames[port]
    return np.r_[one(c[0]),scale(f[:3,3]),f[:3,1],scale(c[3],4),scale(len(info.conns),16)]


class Features:
    def __init__(self,vectors):
        self.v=vectors
        projection=np.random.default_rng(1947).normal(size=(len(next(iter(vectors.values()))),24)).astype('f')/np.sqrt(24)
        self.reduced={text:(v@projection).astype('f') for text,v in vectors.items()}

    def context(self,g,caption):
        texts=[describe(p,c) for p,c in zip(g.part_ids,g.colors)]
        return np.r_[self.reduced[caption],np.mean([self.reduced[t] for t in texts],axis=0),
                     scale(len(texts),8)].astype('f')

    def placements(self,g,caption,recipes):
        context=self.context(g,caption); center=g.transforms[:,:3,3].mean(axis=0)
        counts=Counter(g.part_ids)
        recipe_features=[]
        for r in recipes:
            text=describe(r.part,r.color)
            recipe_features.append(np.r_[self.reduced[text],self.v[text]@self.v[caption],
                np.sqrt(len(r.sources))/5,scale(counts[r.part],3),site_features(r.part,r.cp),
                scale(r.rel[:3,3]),r.rel[:3,:3].ravel()].astype('f'))
        actions=[];blocks=[]
        for node,port in exposed_ports(g):
            pid=g.part_ids[node];info=_part_info(pid)
            ids=[j for j,r in enumerate(recipes) if r.interface==info.conns[port][:3]]
            if not ids:continue
            frame=g.transforms[node]@info.frames[port]
            text=describe(pid,g.colors[node])
            site=np.r_[context,self.reduced[text],self.v[text]@self.v[caption],site_features(pid,port),
                       scale(frame[:3,3]-center),scale(-frame[1,3]),frame[:3,1],node/max(1,len(g.part_ids)-1)]
            blocks.append(np.column_stack((np.broadcast_to(site,(len(ids),len(site))),
                [recipe_features[j] for j in ids],[float(pid in recipes[j].hosts) for j in ids])).astype('f'))
            actions.extend((node,port,j) for j in ids)
        return actions,torch.from_numpy(np.concatenate(blocks)) if blocks else None

    def ports(self,g,caption):
        child=len(g.part_ids)-1;pid=g.part_ids[child]
        all_ports=[p for n,p in exposed_ports(g) if n==child]
        info=_part_info(pid);center=g.transforms[:,:3,3].mean(axis=0)
        text=describe(pid,g.colors[child])
        base=np.r_[self.context(g,caption),self.reduced[text],self.v[text]@self.v[caption]]
        features=[]
        for p in all_ports:
            world=g.transforms[child]@info.frames[p]
            features.append(np.r_[base,site_features(pid,p),scale(world[:3,3]-center),
                                  scale(-world[1,3]),world[:3,1]])
        return all_ports,torch.tensor(np.asarray(features),dtype=torch.float32) if features else None


def check_proposal(g,act,recipes):
    n,p,j=act;r=recipes[j]
    pose=g.transforms[n]@_part_info(g.part_ids[n]).frames[p]@r.rel
    mats=np.concatenate([g.transforms,pose[None]])
    placed=replace(g,part_ids=g.part_ids+(r.part,),colors=g.colors+(r.color,),transforms=mats)
    new=bricknet.parse_ldr(bricknet.graph_to_ldr(placed))
    if new.part_ids!=placed.part_ids or new.colors!=placed.colors or not np.allclose(new.transforms,mats,rtol=0,atol=1e-6):
        return None,'reconstruction/part_color_or_pose'
    keys=edge_keys(new)
    if not edge_keys(g)<=keys or frozenset(((n,p),(len(g.part_ids),r.cp))) not in keys:
        return None,'reconstruction/required_connection'
    new=replace(new,transforms=mats)
    result=evaluate(new,ROOT/'data/resources',PROFILE)
    if result['status']=='PASS':return new,'PASS'
    return None,result['status']+'/'+result['reason']


def propose(g,act,recipes):
    return check_proposal(g,act,recipes)[0]


def target_match(a,recipes,t,strict=False,g=None):
    n,p,j=a;r=recipes[j]
    if (r.part,n,p)!=(t['part_id'],t['host_node'],t['host_port']):return False
    if not strict:return True
    return r.color==t['color'] and r.cp==t['child_port'] and np.allclose(
        _part_info(g.part_ids[n]).frames[p]@r.rel,t['child_in_host_frame'],atol=1e-5,rtol=0)


def selected_port(model,features,g,caption):
    ports,x=features.ports(g,caption)
    return ports[int(model(x).flatten().argmax())] if ports else None


def decisions(g,cap,recipes,features,first,port):
    acts,x=features.placements(g,cap,recipes)
    if x is not None:
        # Stable tie order depends only on donor recipes and current graph.
        order=torch.argsort(first(x).flatten(),descending=True,stable=True).tolist()
        for probes,idx in enumerate(order[:PROBE_LIMIT],1):
            new=propose(g,acts[idx],recipes)
            if new is not None:
                return acts,acts[idx],selected_port(port,features,new,cap),probes
    return acts,None,None,min(PROBE_LIMIT,len(acts))

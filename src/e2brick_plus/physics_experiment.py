"""Bounded Stage 2 experiment support; no training or evaluation-set access."""
from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path

import bricknet
import numpy as np
from bricknet.core import Graph, Part, StudEdge, StudSub, Tree, _STUD_MATES
from bricknet.graph import _graph_from_arrays

from .physics import verify_equilibrium
from .physics_bricknet import prepare_assembly


def selected_train_graphs(root, count=24):
    """First N provisional TRAIN sources by registration order, no outcome filter."""
    root = Path(root)
    rows=[]
    with (root/'data/manifests/sft_registration/source_groups.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['development_split']=='TRAIN':
                rows.append(row)
            if len(rows)==count:
                break
    with np.load(root/'data/manifests/sft_registration/derived_graphs.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    for row in rows:
        i=row['graph_index'];n=slice(*arrays['node_ptr'][i:i+2]);e=slice(*arrays['edge_ptr'][i:i+2])
        graph=_graph_from_arrays(arrays['part_ids'][n],arrays['colors'][n],arrays['edge_kind'][e],
            arrays['edge_idx'][e],arrays['edge_yaw'][e],arrays['edge_flip'][e],arrays['edge_rot'][e],
            arrays['transforms'][n] if 'transforms' in arrays else None)
        yield row,graph


def catalog_cases():
    """All 32 combinations are retained; pairing is geometric, not outcome based."""
    cat=bricknet.load_catalog();conns=bricknet.load_connector_list()
    for base,child,end,yaw in itertools.product(['3005','3001'],['3039','4286','41770','43723'],[0,-1],[0,180]):
        a,b=cat.stem_to_id[base],cat.stem_to_id[child]
        pairs=[(ca,cb) for ca in conns[a] for cb in conns[b]
               if ca[0]=='stud' and cb[0]=='hole' and tuple(sorted([ca[1],cb[1]])) in _STUD_MATES]
        ca,cb=pairs[end]
        tree=Tree((Part(a,4),Part(b,4)),(StudEdge(0,1,StudSub[ca[1]],StudSub[cb[1]],ca[3],cb[3],yaw=yaw),))
        # Reparse to retain every coincident connector, rather than undercounting engagements.
        graph=bricknet.parse_ldr(bricknet.graph_to_ldr(bricknet.tree_to_graph(tree)))
        name=f'catalog_{base}_{child}_{"first" if end==0 else "last"}_yaw{yaw}'
        yield name,graph,{'origin':'CATALOG_CONTROLLED_FIXTURE','base':base,'child':child,
                         'pair_endpoint':end,'yaw_degrees':yaw,'all_engagements_reinferred':True}


def conditions():
    rows=[{'name':f'mass{m:g}_strength{s:g}','mass_scale':m,'strength_scale':s,
           'mass_mode':'catalog_then_aabb','com_offset_world_m':[0,0,0]}
          for m,s in itertools.product([.5,1.,2.],[.1,1.,10.])]
    rows.append({'name':'catalog_only','mass_scale':1.,'strength_scale':1.,
                 'mass_mode':'catalog_only','com_offset_world_m':[0,0,0]})
    for x in [-.001,.001]:
        rows.append({'name':f'com_world_x_{x:g}','mass_scale':1.,'strength_scale':1.,
                     'mass_mode':'catalog_then_aabb','com_offset_world_m':[x,0,0]})
    return rows


def evaluate_conditions(graph,resources,profile,rows):
    # Geometry and contacts are prepared only once per case. Strict catalog-only
    # results remove fallback masses from the same model, preserving poses.
    prepared_model,info=prepare_assembly(graph,resources,profile)
    if prepared_model is None:
        return {'preparation':info,'observations':[{'condition':r,'status':info['status'],
                'reason':info['reason']} for r in rows]}
    observations=[]
    for row in rows:
        bodies=[]
        for body,prop in zip(prepared_model['bodies'],info['body_properties']):
            mass=body.mass_kg
            if row['mass_mode']=='catalog_only' and prop['mass_source']['method']!='CATALOG_REPORTED':
                mass=None
            bodies.append(replace(body,mass_kg=None if mass is None else mass*row['mass_scale'],
                          com_m=tuple(np.asarray(body.com_m)+row['com_offset_world_m'])))
        joints=[replace(j,lower=tuple(np.asarray(j.lower)*row['strength_scale']),
                        upper=tuple(np.asarray(j.upper)*row['strength_scale'])) for j in prepared_model['joints']]
        model={**prepared_model,'bodies':bodies,'joints':joints}
        outcome=verify_equilibrium(**model,gravity=profile['gravity_m_s2'],time_limit_s=profile['per_solve_time_limit_s'])
        observations.append({'condition':row,**outcome})
    return {'preparation':info,'base_model':{k:[asdict(x) for x in v] for k,v in prepared_model.items()},
            'observations':observations}

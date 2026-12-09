"""Fixed-floor release checks along recorded BrickNet SFT placement paths."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
import lzma
import os
from pathlib import Path
import zipfile

import bricknet
import numpy as np
from bricknet.core import Tree
from e2brick_plus.backend import realize_graph
from e2brick_plus.decisions import graph_from_payload, seat_once
from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.thesis_physics import ROOT, thesis_profile

FAMILIES = ('ball','fixed','hinge','axle','stud')
RESOURCES = ROOT/'data/resources'


def select():
    registration = ROOT/'data/manifests/sft_registration/source_groups.jsonl'
    train = {r['raw_source_id'] for r in map(json.loads,registration.open()) if r['development_split']=='TRAIN'}
    selected, counts, seen = [], Counter(), set()
    with zipfile.ZipFile(ROOT/'bricknet-release.zip') as z, z.open('bricknet-release/paths_sft.jsonl.xz') as member:
        with lzma.open(member,'rt') as stream:
            for index,line in enumerate(stream):
                r=json.loads(line)
                s=r['source']
                if s not in train or s in seen or not r['complete_npz'] or not 4<=r['nodes']<=12:
                    continue
                kinds={s.split()[1] for s in r['path'].splitlines()[2::2]}
                family=next(f for f in FAMILIES if f in kinds)
                if counts[family]==4:continue
                selected.append({**r,'archive_row_zero_based':index,'group':family})
                seen.add(s)
                counts[family]+=1
                if len(selected)==20:break
    if len(selected)!=20:raise ValueError('Incomplete five-family path panel')
    return selected


def summarize(graph,profile):
    r=evaluate(graph,RESOURCES,profile)
    phys=r.get('physics',{})
    return dict(status=r['status'],reason=r['reason'],edges=len(graph.edges),
                ground_contact_points=r.get('ground_contacts'),blocked_part=r.get('stem'),
                utilization=phys.get('connector_load',{}).get('minimum_capacity_multiplier'),
                body_properties=r.get('body_properties',[]),loads=r.get('connection_loads',[]),
                input_sha256=r['input_sha256'])


def path_steps(tree,profile):
    offset=None
    last_pose=None
    previous_edges=set()
    steps=[]
    names=bricknet.load_catalog().id_to_stem
    for n in range(1,len(tree.parts)+1):
        recorded=bricknet.tree_to_graph(Tree(tree.parts[:n],tree.edges[:n-1]))
        result,mats=realize_graph(recorded)
        step=dict(n=n,added_part=names[recorded.part_ids[-1]],tree_edges=len(recorded.edges))
        steps.append(step)
        if mats is None:
            step.update(status='UNKNOWN',reason=result.reason)
            continue
        if offset is None:
            if n!=1:raise ValueError('Missing initial floor reference')
            seated,_=seat_once(replace(recorded,transforms=mats),RESOURCES)
            offset=seated.transforms[0,:3,3]-mats[0,:3,3]
        mats[:,:3,3]+=offset
        if last_pose is not None:
            np.testing.assert_allclose(mats[:len(last_pose)],last_pose,rtol=0,atol=1e-8)
        last_pose=mats
        posed=replace(recorded,transforms=mats)
        inferred=bricknet.parse_ldr(bricknet.graph_to_ldr(posed))
        if inferred.part_ids!=posed.part_ids or not np.allclose(inferred.transforms,mats,atol=1e-6,rtol=0):
            step.update(status='UNKNOWN',reason='path_to_geometry_identity_mismatch')
        elif not (previous_edges|edge_keys(recorded)).issubset(edge_keys(inferred)):
            step.update(status='UNKNOWN',reason='recorded_connection_not_recovered')
        else:
            previous_edges=edge_keys(inferred)
            step.update(summarize(replace(inferred,transforms=mats),profile))
    return offset.tolist(),steps


def sequence_status(steps):
    if any(x['status']=='FAIL' for x in steps):return 'FAIL'
    if all(x['status']=='PASS' for x in steps):return 'PASS'
    return 'UNKNOWN'


def archived_case(profile):
    path=ROOT/'outputs/next_model/thesis_freeze_20261118T121959Z/confirmation_oracle/52298.json'
    data=json.loads(path.read_bytes())
    branch=next(b for b in data['branches'] if b['index']==10)
    steps=[]
    last=None
    for record in [data['qualified'],*branch['receipts']]:
        graph=graph_from_payload(record['endpoint'])
        if last is not None:
            assert graph.part_ids[:-1]==last.part_ids
            np.testing.assert_allclose(graph.transforms[:-1],last.transforms,rtol=0,atol=1e-8)
            assert edge_keys(last).issubset(edge_keys(graph))
        steps.append(dict(n=len(graph.part_ids),added_part=bricknet.load_catalog().id_to_stem[graph.part_ids[-1]]
                          if last is not None else None,**summarize(graph,profile)))
        last=graph
    return dict(source=52298,branch=10,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                floor='archived world floor',steps=steps,status=sequence_status(steps))


def run():
    os.environ.setdefault('BRICKNET_DATA',str(RESOURCES))
    profile={**thesis_profile(),'ground_seating_mode':'maintain_world_floor'}
    rows=[]
    for r in select():
        sample=bricknet.parse_sample(r['path'])
        if sample.error or len(sample.tree.parts)!=r['nodes']:raise ValueError(r['source'])
        offset,steps=path_steps(sample.tree,profile)
        rows.append({**r,'floor_translation_ldu':offset,'steps':steps,'status':sequence_status(steps)})
    return dict(profile=profile,paths=rows,archived_case=archived_case(profile))


if __name__=='__main__':
    data=run()
    (ROOT/'outputs/thesis_physics/recorded_paths.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(Counter(r['status'] for r in data['paths']))
    print(Counter((s['status'],s['reason']) for r in data['paths'] for s in r['steps']))
    print([(s['n'],s['status'],s['reason'],s.get('utilization')) for s in data['archived_case']['steps']])

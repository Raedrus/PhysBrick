"""Build a family-isolated, reference-conditioned reuse training corpus."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import sqlite3

import bricknet
from bricknet.graph import _part_info, _graph_from_arrays, ry4
import numpy as np

from e2brick_plus.backend import realize_graph, check_collision
from e2brick_plus.decisions import connected_order, seat_once, subgraph, graph_payload, graph_from_payload
from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.thesis_physics import ROOT
from selector import PROFILE, evaluate, exposed_ports, check_proposal, Recipe

OUT=ROOT/'data/placement_memory/multigoal_v1'
REG=ROOT/'data/manifests/sft_registration'
RES=ROOT/'data/resources'
BANK=ROOT/'data/placement_memory/reusable_placements.sqlite3'
TEST=ROOT/'outputs/thesis_physics/frozen_sink_test/cohort.json'
CAT=bricknet.load_catalog()
GOALS={
    'sink':(r'\b(sinks?|washbasins?|washstands?)\b',r'\b(faucets?|taps?)\b'),
    'flower':(r'\b(flowers?|blossoms?|bouquet)\b',r'\b(stems?|stalks?|petals?|blooms?)\b'),
    'flag':(r'\b(flags?|banners?)\b',r'\b(poles?|flags?|mast|banner)\b'),
    'lamp':(r'\b(lamps?|lanterns?)\b',r'\b(shades?|lampshades?|lamp shades?)\b'),
    'light':(r'\b(cars?|vehicles?|trucks?|locomotives?|trains?|karts?|tractors?)\b',r'\b(headlights?|headlamps?|head lights?)\b'),
    'steering':(r'\bsteering wheel\b',r'\b(cars?|vehicles?|cockpit|truck|kart|boat|buggy|driver|tractor|dashboard|steering column)\b'),
}


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def lines(name,rows):
    (OUT/name).write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows))


def feature(goal,name,color):
    if goal=='sink':return name.startswith('tap ')
    if goal=='flower':return name.startswith('plant flower') and not any(w in name for w in ('stem','leaves','stalk'))
    if goal=='flag':return name.startswith('flag ')
    if goal=='lamp':return 'lampshade' in name or 'lamp shade' in name or name.startswith(('dish ','cone '))
    if goal=='light':
        return name.startswith(('tile 1x1 round','plate 1x1 round','brick 1x1 round')) and 'trans' in CAT.code_to_color.get(color,'')
    return 'steering' in name and 'wheel' in name and not any(w in name for w in ('hub','holder','chassis','gear'))


def stage_receipt(g):
    v=evaluate(g,RES,PROFILE)
    return [v['status'],v['reason'],v['input_sha256']]


def inventory(parts):
    return tuple(sorted(int(p) for p in parts))


def enroll():
    registry={r['raw_source_id']:r for r in map(json.loads,(REG/'source_groups.jsonl').open()) if r['development_split']=='TRAIN'}
    held=json.loads(TEST.read_text())['cases'];held_families={r['family'] for r in held}
    # Prior frozen-test audit identified this development sink as a close design sibling.
    blocked=held_families|{registry[21123]['group_id']}
    with np.load(REG/'derived_graphs.npz') as z:d={k:z[k] for k in z.files}
    def cut(r,k):
        return slice(*d[k][r['graph_index']:r['graph_index']+2])
    def inv(r):return inventory(d['part_ids'][cut(r,'node_ptr')])
    blocked_inv={inv(r) for r in registry.values() if r['group_id'] in blocked}
    blocked_hash={r['graph_sha256'] for r in registry.values() if r['group_id'] in blocked}
    captions=defaultdict(dict)
    for c in map(json.loads,lzma.open(ROOT/'data/raw/bricknet_release/captions_sft.jsonl.xz','rt')):
        s=c['id']
        if s not in registry or registry[s]['group_id'] in blocked:continue
        for k,pats in GOALS.items():
            if k not in captions[s] and all(re.search(p,c['caption'],re.I) for p in pats):
                captions[s][k]=c['caption']
    seen=set(blocked);hashes=set(blocked_hash);inventories=set(blocked_inv);work=[]
    enrolled=Counter()
    for s in sorted(captions):
        r=registry[s];n=cut(r,'node_ptr');pids=d['part_ids'][n];iv=inventory(pids)
        if not 3<=len(pids)<=24 or r['group_id'] in seen or iv in inventories or r['graph_sha256'] in hashes:continue
        for k,cap in captions[s].items():
            if k in ('light','lamp') and enrolled[k]>=100:continue
            targets=[j for j,p in enumerate(pids) if feature(k,CAT.id_to_name[p],int(d['colors'][n][j]))]
            if k=='light' and len(targets)!=1:continue
            if not targets:continue
            e=cut(r,'edge_ptr');g=_graph_from_arrays(pids,d['colors'][n],*(d[key][e] for key in ('edge_kind','edge_idx','edge_yaw','edge_flip','edge_rot')),None)
            work.append((dict(source=s,family=r['group_id'],graph_hash=r['graph_sha256'],goal=k,caption=cap,parts=len(pids)),g,targets))
            enrolled[k]+=1;seen.add(r['group_id']);hashes.add(r['graph_sha256']);inventories.add(iv)
            break
    assert len(held_families)==23 and not blocked.intersection(w[0]['family'] for w in work)
    write('split.json',dict(test_manifest_sha256=hashlib.sha256(TEST.read_bytes()).hexdigest(),excluded_test_families=sorted(held_families),quarantined_design_siblings=[21123],blocked_families=sorted(blocked),
          excluded_test_inventories=len(blocked_inv),recipient_dedup='one family, graph hash and part multiset per whole source; ascending source ID'))
    return work,blocked,blocked_inv,registry,inv


def edges_to(g,j):
    for e in g.edges:
        a,b=int(e['a']),int(e['b'])
        if j==b:yield a,int(e['a_conn']),int(e['b_conn'])
        elif j==a:yield b,int(e['b_conn']),int(e['a_conn'])


def teacher(w):
    row,g,targets=w
    verdict,m=realize_graph(g)
    if m is None:return row|dict(stage='pose',reason=verdict.reason),None
    # Orient ordinary brick/plate studs upright by their majority local down direction.
    axes=[a for a in np.vstack((np.eye(3),-np.eye(3)))]
    ordinary=[i for i,p in enumerate(g.part_ids) if CAT.id_to_name[p].startswith(('plate ','brick '))]
    down=np.sum(m[ordinary,:3,1],axis=0) if ordinary else np.array([0.,1,0])
    axis=max([axes[1]]+axes,key=lambda a:float(a@down))
    x=np.eye(3)[int(np.argmin(np.abs(axis)))]; rot=np.eye(4);rot[:3,:3]=np.stack((x,axis,np.cross(x,axis)))
    whole=replace(g,transforms=rot@m)
    # One fixture per source; require the entire remainder to stay connected.
    candidates=[]
    for target in targets:
        for support in sorted({n for n,_,_ in edges_to(g,target)}):
            keep=[i for i in range(len(m)) if i not in (support,target)]
            before=subgraph(whole,keep)
            if len(before.components)!=1 or not any(n in keep for n,_,_ in edges_to(g,support)):continue
            candidates.append((target,support,keep,before))
    if not candidates:return row|dict(stage='fixture',reason='no_connected_full_remainder'),None
    # No truncation to a fortunate subassembly. Try alternative reference supports, keeping
    # the first fully certified past prefix; a verified original suffix is preferred.
    failure=None;fallback=None
    for target,support,keep,before in candidates:
        seated,root=seat_once(before,RES)
        order=connected_order(seated,root)
        offset=seated.transforms[0,:3,3]-before.transforms[0,:3,3]
        mats=whole.transforms.copy();mats[:,:3,3]+=offset;oriented=replace(whole,transforms=mats)
        ids=[keep[i] for i in order];receipts=[]
        for i in range(1,len(ids)+1):
            rec=stage_receipt(subgraph(oriented,ids[:i]));receipts.append(rec)
            if rec[0]!='PASS':break
        if receipts[-1][0]!='PASS':
            if failure is None:failure=dict(stage='prefix',reason='/'.join(receipts[-1][:2]))
            continue
        full_ids=ids+[support,target]
        full=subgraph(oriented,full_ids)
        next_receipts=[stage_receipt(subgraph(full,list(range(k)))) for k in (len(ids)+1,len(ids)+2)]
        fx=dict(prefix_nodes=ids,source_support_node=support,source_feature_node=target,reference=graph_payload(full),
                prefix_receipts=receipts,reference_suffix=next_receipts)
        if all(v[0]=='PASS' for v in next_receipts):return row|dict(stage='ready',reference_pass=True),fx
        if fallback is None:fallback=fx
    if fallback:return row|dict(stage='ready',reference_pass=False),fallback
    return row|failure,None


def add_record(bank,p,c,cp,host,hp,relative,donor):
    interface=tuple(_part_info(host).conns[hp][:3])
    local=np.linalg.solve(_part_info(host).frames[hp],relative)
    key=(int(p),int(cp),interface,tuple(np.rint(local.ravel()*1e5).astype(int)))
    bank[key].append((dict(donor,color=int(c)),local))


def donor_bank(fx,blocked,blocked_inv,registry,inv):
    bank=defaultdict(list)
    with sqlite3.connect(f'file:{BANK}?mode=ro',uri=True) as db:
        for raw,f,s,t,step in db.execute('select action,source_family,source,trace,step from reusable_placements join observations on transition_id=id join traces on trace=path order by trace,step'):
            if f in blocked or s not in registry or registry[s]['group_id'] in blocked or inv(registry[s]) in blocked_inv:continue
            a=json.loads(raw);add_record(bank,a['part_id'],a['color'],a['child_port'],a['host_part'],a['host_port'],a['child_in_host_frame'],
                             dict(family=f,source=s,trace=t,step=step,origin='passing_bank'))
    for row,fixture in fx:
        if not row.get('reference_pass'):continue
        g=graph_from_payload(fixture['reference'])
        for j in range(1,len(g.part_ids)):
            for n,h,cp in edges_to(g,j):
                if n>=j:continue
                add_record(bank,g.part_ids[j],g.colors[j],cp,g.part_ids[n],h,np.linalg.solve(g.transforms[n],g.transforms[j]),
                           dict(family=row['family'],source=row['source'],step=j+1,origin='certified_collection_build'))
    return bank


@lru_cache(32768)
def support_ports(pid,interfaces):
    return [i for i,c in enumerate(_part_info(pid).conns) if tuple(c[:3]) in interfaces]


def reconstruct(g,p,col,mat):
    placed=replace(g,part_ids=g.part_ids+(p,),colors=g.colors+(col,),transforms=np.concatenate((g.transforms,mat[None])))
    recovered=bricknet.parse_ldr(bricknet.graph_to_ldr(placed))
    if recovered.part_ids!=placed.part_ids or recovered.colors!=placed.colors or not np.allclose(placed.transforms,recovered.transforms,atol=1e-6,rtol=0):return None
    if not edge_keys(g)<=edge_keys(recovered):return None
    return replace(recovered,transforms=placed.transforms)


def grade(w):
    row,fx=w
    if fx is None:return row,[],None
    full=graph_from_payload(fx['reference']);k=len(full.part_ids)-2
    g=subgraph(full,list(range(k)));support=full.part_ids[k];feature_id=full.part_ids[-1]
    ref_edges=[(h,cp) for n,h,cp in edges_to(full,k+1) if n==k]
    allowed=tuple(sorted({tuple(_part_info(support).conns[h][:3]) for h,_ in ref_edges},key=str))
    # Preserve all reference contacts to bricks outside the replacement pair.
    keep_feature={key for key in edge_keys(full) if any(n==k+1 for n,_ in key) and not any(n==k for n,_ in key)}
    positions=np.stack([(full.transforms[k]@_part_info(support).frames[h])[:3,3] for h,_ in ref_edges])
    bank=GLOBAL_BANK;family=row['family'];col=full.colors[k];candidates={}
    for n,h in exposed_ports(g):
        hp=_part_info(g.part_ids[n]);iface=tuple(hp.conns[h][:3]);anchor=g.transforms[n]@hp.frames[h]
        for key,entries in bank[iface]:
            p,cp,_,_=key
            record=next(((d,rel) for d,rel in entries if d['family']!=family and d['source']!=row['source']),None)
            if record is None:continue
            donor,rel=record;ports=support_ports(p,allowed)
            if not ports:continue
            sw=anchor@rel;at=sw@_part_info(p).frames[ports]
            gap=float(np.linalg.norm(at[:,:3,3][:,None]-positions,axis=2).min())
            # Include near misses to learn to reject unusable supports; final labels require
            # reconstructed endpoints, unchanged prefix and full two-step physics.
            if gap>20.001:continue
            tag=(p,tuple(np.rint(sw[:3].ravel()*1e5).astype(int)))
            priority=(round(gap,5),n,h,cp,donor['source'])
            if tag not in candidates or priority<candidates[tag][0]:
                candidates[tag]=(priority,n,h,p,cp,donor,rel,sw)
    # Interleave distinct part IDs at similar interface distances. No reference support
    # identity or checker result used for the tie order.
    items=sorted(candidates.values(),key=lambda v:(v[0][0],v[3],v[0][1:]))
    groups=defaultdict(list)
    for v in items:groups[v[3]].append(v)
    ordered=sorted((round(v[0][0],5),j,p,v[0],v) for p,gg in groups.items() for j,v in enumerate(gg))
    records=[]
    for _,__,___,____,v in ordered[:80]:
        priority,n,h,p,cp,donor,rel,sw=v
        mid,s1=check_proposal(g,(n,h,0),[Recipe(p,col,cp,tuple(_part_info(g.part_ids[n]).conns[h][:3]),rel,set(),set())])
        s2=None; state='unresolved'
        if mid is None:
            if s1=='NOT_RUN/collision_not_pass':
                ck=check_collision(g.part_ids+(p,),np.concatenate((g.transforms,sw[None])),RES)
                if ck.status=='FAIL':state='negative'
            elif s1.startswith('FAIL/'):state='negative'
            elif s1=='reconstruction/required_connection':
                # The declared binding can have a different equivalent connector.
                # Check the physical assembly and recover the effective contact.
                actual=reconstruct(g,p,col,sw)
                if actual is not None:
                    if not list(edges_to(actual,k)):state='negative'
                    else:
                        status,why,_=stage_receipt(actual);s1=status+'/'+why
                        if status=='PASS':mid=actual
                        if status=='FAIL':state='negative'
        if mid is not None:
            assert np.allclose(mid.transforms[:-1],g.transforms,atol=1e-6,rtol=0)
            end=reconstruct(mid,feature_id,full.colors[-1],full.transforms[-1])
            if end is None:s2='reconstruction_unverified'
            else:
                correct=any(n2==k for n2,_,_ in edges_to(end,k+1))
                if not correct or not keep_feature<=edge_keys(end):
                    state='negative';s2='required_feature_contact_absent'
                else:
                    status,reason,_=stage_receipt(end);s2=status+'/'+reason
                    if status=='PASS':state='positive'
                    elif status=='FAIL':state='negative'
                    elif reason=='collision_not_pass' and check_collision(end.part_ids,end.transforms,RES).status=='FAIL':state='negative'
        records.append(dict(source=row['source'],family=family,goal=row['goal'],donor=donor,support=p,color=col,
                     anchor=[n,h],child_port=cp,support_transform=sw.tolist(),rank=len(records)+1,outcome=state,
                     equivalent_to_demonstrated_support=bool(p==support and np.allclose(sw,full.transforms[k],atol=1e-5,rtol=0)),
                     support_status=s1,feature_status=s2,formed_support_contacts=list(edges_to(mid,k)) if mid is not None else []))
    row=row|dict(candidate_pool=len(items),tested=len(records),counts=dict(Counter(r['outcome'] for r in records)))
    return row,records,fx


if __name__=='__main__':
    os.environ.setdefault('BRICKNET_DATA',str(RES))
    OUT.mkdir(parents=True,exist_ok=True)
    work,blocked,blocked_inv,registry,inv=enroll()
    print('enrolled',Counter(w[0]['goal'] for w in work),flush=True)
    with ProcessPoolExecutor(4) as pool:fx=list(pool.map(teacher,work,chunksize=2))
    print('prefix results',Counter(r['stage'] for r,_ in fx),flush=True)
    bank=donor_bank(fx,blocked,blocked_inv,registry,inv)
    GLOBAL_BANK=defaultdict(list)
    for key,entries in bank.items():GLOBAL_BANK[key[2]].append((key,entries))
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(grade,fx,chunksize=1))
    labels=[a for _,records,_ in results for a in records]
    lines('labels.jsonl',labels);lines('builds.jsonl',[r for r,_,__ in results]);lines('fixtures.jsonl',[{'source':r['source'],**f} for r,_,f in results if f])
    print('positive builds',Counter(r['goal'] for r,_a,_b in results if r.get('counts',{}).get('positive')),flush=True)

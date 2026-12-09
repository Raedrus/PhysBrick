"""Import independently checked, fixed-frame TRAIN programs with a rigid full-source identity test."""
import gzip,itertools,json,lzma
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import bricknet
from bricknet.graph import _graph_from_arrays
from common import C,BASE,N,load,save,activate
from procedure_model import steps
from world import geometry
from run_profile import digest
D=BASE/'framed_experience'
def frames():
    choices={(0,1,0):np.eye(3)}
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1,-1),repeat=3):
            m=np.eye(3)[:,order]*signs
            if np.linalg.det(m)>0:choices.setdefault(tuple(map(int,m[1])),m)
    return choices
def verify_program(code,R):
    proof=[];pre='';g=offset=None
    for action in steps(code):
        pre+=action;tree=bricknet.parse_sample(pre)
        if tree.error:return None,'parse'
        try:end,offset,why=geometry(tree.tree,g,offset,root_rotation=R)
        except (KeyError,FileNotFoundError):return None,'missing_geometry'
        if end is None:return None,why
        r=C.stage_receipt(end)
        if r[0]!='PASS':return None,r[1]
        proof.append(r);g=end
    return (g,proof),'PASS'
def identity(original,g):
    pose,m=N.realize_graph(original)
    if m is None:return None
    a=list(zip(original.part_ids,original.colors));b=list(zip(g.part_ids,g.colors))
    if Counter(a)!=Counter(b):return None
    for root in (j for j,v in enumerate(a) if v==b[0]):
        matched=g.transforms[0]@np.linalg.inv(m[root])@m
        dist=abs(matched[:,None]-g.transforms[None,:]).max(axis=(2,3))
        for j,v in enumerate(a):
            dist[j,[i for i,x in enumerate(b) if x!=v]]=1.e6
        src,dst=linear_sum_assignment(dist)
        if max(dist[src,dst])>1.e-5:continue
        permutation=dict(zip(src,dst))
        required={frozenset(((int(permutation[i]),port) for i,port in edge)) for edge in N.edge_keys(original)}
        if required<=N.edge_keys(g):return list(map(int,dst))
    return None
def main():
    activate(C);dirs=frames()
    f=Path('sidequest/20261129-root-frame-ceiling/RESULT.json.gz')
    with gzip.open(f,'rt') as h:ceiling=json.load(h)['rows']
    cohort={r['source']:r for r in load(BASE/'support_repair/cohort.json')}
    reg={r['raw_source_id']:r for r in map(json.loads,(C.REG/'source_groups.jsonl').open())}
    sources={r['source'] for r in ceiling};caps={}
    with lzma.open(C.ROOT/'data/raw/bricknet_release/captions_sft.jsonl.xz','rt') as h:
        for r in map(json.loads,h):
            if r['id'] in sources:caps.setdefault(r['id'],r['caption'])
    forbidden=set(load(BASE/'experience_refit/split.json')['excluded_sink_families'])
    for p in ('structure_memory/reserved.json','structure_memory/fit/previous_test.json','component_policy/natural/earlier_exposures.json'):
        forbidden.update(r['family'] for r in load(BASE/p) if 'family' in r)
    fitted={r['family'] for r in load(BASE/'structure_memory/fit/bank.json')}
    with np.load(C.REG/'derived_graphs.npz') as z:arr={k:z[k] for k in z.files}
    stats=Counter();rows=[];reasons=Counter()
    for r in ceiling:
        choices=[x for x in r['directions'] if x['status']=='PASS']
        if not choices:continue
        stats['earlier_six_direction_witnesses']+=1
        src=r['source'];family=r['family']
        assert reg[src]['group_id']==family and reg[src]['development_split']=='TRAIN'
        if family in forbidden or family in fitted:
            stats['excluded_previous_family']+=1;continue
        entry=cohort[src];code=entry['path'];ix=reg[src]['graph_index']
        n=slice(*arr['node_ptr'][ix:ix+2]);e=slice(*arr['edge_ptr'][ix:ix+2])
        original=_graph_from_arrays(arr['part_ids'][n],arr['colors'][n],*(arr[k][e] for k in ('edge_kind','edge_idx','edge_yaw','edge_flip','edge_rot')),None)
        accepted=[]
        for orient in choices:
            direction=orient['direction'];R=dirs[tuple(direction)]
            result,why=verify_program(code,R)
            if result is None:reasons[why]+=1;continue
            graph,proof=result;order=identity(original,graph)
            if order is None:reasons['source_pose_or_connection_mismatch']+=1;continue
            accepted.append(dict(direction=direction,receipts=proof,original_to_program=order))
        if not accepted:continue
        rows.append(dict(source=src,family=family,caption=caps[src],program=code,frames=accepted))
    path=D/'checked.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    stats.update(dict(new_families=len(rows),verified_frames=sum(len(r['frames']) for r in rows),prefixes=sum(len(r['frames'][0]['receipts']) for r in rows)))
    save(D/'qualification.json',dict(counts=stats,excluded_frame_reasons=reasons,source=digest(f),data=digest(path)))
if __name__=='__main__':main()

"""Collect cap and outward lens placements from the same verified mount."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import time

import numpy as np
from common import BASE,C,N,activate,load,replay,save
from experiments.vlb_pose.probe import options
from run_profile import digest

D=BASE/'caption_reversal'
MOULDS=('plate 1x1 round','tile 1x1 round with groove','plate 1x1 round with open stud')
COLOURS=('trans clear','trans yellow','trans orange')
HOLDERS=('brick 1x1 with studs on four sides','brick 1x1 with headlight','brick 1x1 with stud on 1 side','bracket 1x1 - 1x1 up')
TRAIN_TEXT={
 'up':['The vehicle needs a beacon on its roof.','Give this model a rooftop warning lamp.','Add a signal light to the top of the vehicle.','Finish the roof with a warning beacon.'],
 'side':['Give the vehicle a headlamp shining out from the body.','Add a marker lamp to the side of the vehicle.','Fit an outward-facing running light.','Finish the vehicle with a side marker.']}
TEST_TEXT={
 'up':['The roof beacon is still missing.','Equip this vehicle with a warning light on its roof.','Complete the rooftop signal lamp.','This build calls for a beacon on top.'],
 'side':['The vehicle is missing an outward-facing headlight.','Complete the marker light on the vehicle’s flank.','This build calls for a lamp shining out from the bodywork.','Equip the vehicle with a side running lamp.']}

def vertices(g):
    pieces=[]
    for p,m in zip(g.part_ids,g.transforms):
        v,_=N.collider_geometry(str(C.RES/'cvx'/(C.CAT.id_to_stem[p]+'.cvx.obj')))
        pieces.append(v@m[:3,:3].T+m[:3,3])
    return pieces

def signature(g):
    return tuple(sorted((int(p),int(c),tuple(m.round(4).flat)) for p,c,m in zip(g.part_ids,g.colors,g.transforms)))

def possible_mounts(start,g,shift,proof,rng):
    yield start,g,proof
    holders=list(HOLDERS);rng.shuffle(holders)
    for holder in holders:
        seen=set();count=Counter()
        for _,orient,act,end in options(start,g,shift,holder,'light bluish grey',rng):
            key=signature(end)
            if key in seen or count[orient]>=4:continue
            seen.add(key)
            receipt=C.stage_receipt(end)
            if receipt[0]=='PASS':
                yield start+act,end,proof+[receipt]
                count[orient]+=1
            if sum(count.values())>=8:break

def find(r,start,name,colour,rng):
    g,shift,proof=replay(start,True)
    for prefix,mid,path_proof in possible_mounts(start,g,shift,proof,rng):
        cloud=np.concatenate(vertices(mid));pairs=defaultdict(dict)
        for host,axis,act,end in options(prefix,mid,shift,name,colour,rng):
            if axis in pairs[host]:continue
            m=end.transforms[-1];outward=-m[:3,1]
            v,_=N.collider_geometry(str(C.RES/'cvx'/(C.CAT.id_to_stem[end.part_ids[-1]]+'.cvx.obj')))
            face=(v@m[:3,:3].T+m[:3,3])@outward
            if face.max() < (cloud@outward).max()-1.:continue
            receipt=C.stage_receipt(end)
            if receipt[0]!='PASS':continue
            pairs[host][axis]=dict(action=act,receipt=receipt,world=m.tolist())
            if len(pairs[host])==2:
                return prefix,mid,host,path_proof,pairs[host]
    return None

def main():
    activate(C)
    while not (D/'screened.json').exists():time.sleep(1)
    rows=load(D/'screened.json');assert len(rows)==120
    out=[];reasons={};states=set();prefixes=set()
    for j,r in enumerate(rows):
        key=r['id'];p=D/'starts'/(key+'.json')
        while not p.exists():time.sleep(1)
        s=load(p);split='train' if j<72 else 'test'
        if s['depth']!=2:reasons[key]='no_two_brick_start';continue
        name=MOULDS[j%3];colour=COLOURS[(j//3)%3];rng=random.Random(301304+j)
        got=find(r,s['program'],name,colour,rng)
        if not got:reasons[key]='no_checked_dual_site';continue
        prefix,mid,host,proof,choices=got;sig=signature(mid)
        if sig in states or prefix in prefixes:reasons[key]='duplicate_installed_state';continue
        states.add(sig);prefixes.add(prefix)
        templates=TRAIN_TEXT if split=='train' else TEST_TEXT
        caps={k:rng.choice(v) for k,v in templates.items()}
        record=dict(id=key,family=r['family'],source=r['source'],split=split,prefix=prefix,host=int(host),
            mould=name,colour=colour,start=s['program'],proof=proof,choices=choices,captions=caps)
        out.append(record)
        print(key,split,len(out),flush=True)
    path=D/'cases.json';save(path,out);save(D/'coverage.json',dict(reasons=reasons,
        screened={'train':72,'test':48},eligible=dict(Counter(r['split'] for r in out)),cases_sha256=digest(path)))
if __name__=='__main__':main()

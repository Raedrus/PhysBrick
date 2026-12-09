"""Build stable semantic pose opposites from verified TRAIN continuations."""
from collections import Counter,defaultdict
from functools import lru_cache
import json,random

import bricknet
import numpy as np
from bricknet.tree import i2id,_STUD_MATES
from bricknet.graph import _part_info
from e2brick_plus.interface_generation import exposed_ports
from common import BASE,C,N,activate,replay,save
from run_profile import digest

D=BASE/'vlb_pose'
TRAIN=BASE/'experience_refit/revised'
@lru_cache(maxsize=2048)
def prefix_state(text):
    return replay(text,True)

def commands(g,pid,original_host,relation,rng):
    child=_part_info(pid);opts=[]
    for host,h in exposed_ports(g):
        parent=_part_info(g.part_ids[host]);pc=parent.conns[h]
        for j,cc in enumerate(child.conns):
            if tuple(sorted((pc[1],cc[1]),key=str)) not in _STUD_MATES:continue
            # For a vertical child connector the new Y axis follows the host port.
            if abs(child.frames[j][1,1])>.97:
                alignment=abs((g.transforms[host]@parent.frames[h])[1,1])
                if (relation=='sideface' and alignment<.97) or (relation!='sideface' and alignment>.2):continue
            for yaw in (0,90,180,270):
                opts.append((host!=original_host,rng.random(),f'{i2id(host)} stud {pc[1]} {i2id(pc[3])} {cc[1]} {i2id(cc[3])} {yaw}\n'))
    return [o[2] for o in sorted(opts)]

def main():
    activate(C);rng=random.Random(301269)
    families=defaultdict(list);rows=list(map(json.loads,(TRAIN/'train.jsonl').open()))
    for r in rows:
        keys=r.get('label_clauses',[])
        if len(keys)==1 and keys[0].split()[2] in ('upright','flat','top','sideface'):
            families[r['family']].append(r)
    pairs=[];stats={}
    for family,group in families.items():
        rng.shuffle(group);seen=set();use=0;counts=Counter()
        for r in group:
            lines=r['completion'].splitlines(True);pre=r['prefix']+''.join(lines[:2]);pos=''.join(lines[2:])
            if (pre,lines[2]) in seen:continue
            seen.add((pre,lines[2]))
            g,shift,proof=prefix_state(pre);gp,_,pplus=prefix_state(pre+pos)
            m=gp.transforms[-1];pid=gp.part_ids[-1]
            relation=r['label_clauses'][0].split()[2];side=relation=='sideface'
            if not (abs(m[1,1])<.2 if side else m[1,1]>.97):continue
            host=bricknet.parse_sample(pre+pos).tree.edges[-1].parent
            poses=set()
            for cmd in commands(g,pid,host,relation,rng)[:160]:
                neg=lines[2]+cmd
                tree=bricknet.parse_sample(pre+neg).tree
                end,_,_=N.geometry(tree,g,shift)
                counts['geometry_calls']+=1
                if end is None:continue
                m2=end.transforms[-1]
                if not (m2[1,1]>.97 if side else abs(m2[1,1])<.2):continue
                # A screen rolled onto its side has its native width axis vertical.
                if r['label_clauses'][0].split()[0]=='wind' and abs(m2[1,0])<.97:continue
                pk=tuple(m2.round(5).flat)
                if pk in poses:continue
                poses.add(pk);receipt=C.stage_receipt(end)
                if receipt[0]!='PASS':continue
                assert gp.part_ids==end.part_ids and gp.colors==end.colors and np.allclose(gp.transforms[:-1],end.transforms[:-1])
                pairs.append(dict(family=family,source=r['source'],caption=r['caption'],prefix=pre,
                    positive=pos,negative=neg,clause=r['label_clauses'][0],same_host=tree.edges[-1].parent==host,
                    prefix_proof=proof,positive_receipt=pplus[-1],negative_receipt=receipt,
                    positive_pose=m.tolist(),negative_pose=m2.tolist()))
                use+=1;break
            if use>=12:break
        stats[r['source']]=dict(pairs=use,types_examined=len(seen),**counts)
        print(r['source'],use,flush=True)
    out=D/'pairs.jsonl';out.write_text(''.join(json.dumps(r)+'\n' for r in pairs))
    save(D/'mining.json',dict(training_families=len({r['family'] for r in rows}),eligible=len(families),families=sum(v['pairs']>0 for v in stats.values()),pairs=len(pairs),by_source=stats,sha256=digest(out)))
if __name__=='__main__':main()

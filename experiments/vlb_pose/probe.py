"""Build fresh orientation choices independently of any learned policy."""
from collections import defaultdict
from random import Random
import bricknet
from bricknet.graph import _part_info
from bricknet.tree import i2id,_STUD_MATES
from e2brick_plus.interface_generation import exposed_ports
from common import C,N,activate,load,replay,save
from contrasts import D

# Only clauses with an unambiguous native vertical or horizontal feature axis.
CASES={
'Y01':('windscreen 2x4x2','trans black','up'),'Y02':('tile 1x1 round with groove','white','side'),
'Y04':('windscreen 2x4x2','trans clear','up'),'Y05':('tile 1x2 with groove','white','up'),
'Y07':('plate 2x2','dark green','up'),'Y10':('tile 1x2 with groove','light blue','up'),
'Y14':('windscreen 2x4x2','trans black','up'),'Y16':('windscreen 2x4x2','black','up'),
'Y19':('windscreen 2x4x2','black','up'),'Y22':('plate 1x1 round','trans clear','side'),
'Y35':('antenna 8h whip','white','up'),'Y42':('plate 1x1 round','trans clear','side'),
'Y47':('windscreen 2x4x2','trans clear','up'),'Y51':('windscreen 2x4x2','trans black','up'),
'Y54':('windscreen 2x4x2','trans light blue','up')}
HOLDERS=['brick 1x1 with studs on four sides','brick 1x1 with headlight']
def options(prefix,g,shift,name,col,rng):
    pid=C.CAT.name_to_id[name];ccs=_part_info(pid)
    child=f'{i2id(len(g.part_ids))} {name} | {col}\n'
    items=[]
    for host,h in exposed_ports(g):
        pc=_part_info(g.part_ids[host]).conns[h]
        for j,cc in enumerate(ccs.conns):
            if tuple(sorted((pc[1],cc[1]),key=str)) not in _STUD_MATES:continue
            for yaw in (0,90,180,270):
                cmd=f'{i2id(host)} stud {pc[1]} {i2id(pc[3])} {cc[1]} {i2id(cc[3])} {yaw}\n'
                items.append((host,child+cmd))
    rng.shuffle(items)
    for host,act in items:
        tr=bricknet.parse_sample(prefix+act)
        if tr.error:continue
        end,_,_=N.geometry(tr.tree,g,shift)
        if end is None:continue
        pose=end.transforms[-1];up=pose[1,1]
        if up>.97:axis='up'
        elif abs(up)<.2 and (not name.startswith('windscreen ') or abs(pose[1,0])>.97):axis='side'
        else:continue
        yield host,axis,act,end

def main():
    activate(C);qs={r['id']:r for r in load(D/'queries.json')}
    targets={r['id']:r for r in load(D/'tasks.json')};out={}
    for i,(name,col,axis) in CASES.items():
        q=qs[i];start=q['program'];rng=Random(i)
        g,shift,sproof=replay(start,True)
        def paths():
            yield start,g,sproof
            for holder in HOLDERS:
                seen=set();n=0
                for _,orient,act,end in options(start,g,shift,holder,'light bluish grey',rng):
                    if orient!='up':continue
                    pos=tuple(end.transforms[-1].round(5).flat)
                    if pos in seen:continue
                    seen.add(pos);ok=C.stage_receipt(end)
                    if ok[0]=='PASS':
                        yield start+act,end,sproof+[ok];n+=1
                    if n>=4:break
        chosen=None;attempts=0
        for prefix,mid,proof in paths():
            attempts+=1;safe=defaultdict(dict)
            for host,orient,act,end in options(prefix,mid,shift,name,col,rng):
                if orient in safe[host]:continue
                ok=C.stage_receipt(end)
                if ok[0]!='PASS':continue
                safe[host][orient]=dict(action=act,pose=end.transforms[-1].tolist(),receipt=ok)
                if len(safe[host])==2:
                    chosen=dict(prefix=prefix,host=host,choices=safe[host],prefix_receipts=proof);break
            if chosen:break
        out[i]=dict(caption=q['caption'],target=targets[i]['target'],part=name,colour=col,
                    correct_axis=axis,attempted_prefixes=attempts,matched=chosen)
        print(i,bool(chosen),attempts,flush=True)
    save(D/'probe.json',out)
if __name__=='__main__':main()

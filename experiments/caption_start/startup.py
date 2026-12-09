"""Bounded joint selection of the first two placements."""
import hashlib
import bricknet
import numpy as np
from bricknet.graph import sample_tree
from base_rule import anchor, matches
from memory import live

N=live.native
C=live.C


def seed_for(caption,prefix):
    return int(hashlib.sha256((caption+prefix).encode()).hexdigest()[:8],16)


def on_base(g,rule):
    if not rule or g is None:return False
    for p,c,m in zip(g.part_ids,g.colors,g.transforms):
        if matches(C.CAT.id_to_name[p],C.CAT.code_to_color.get(c,''),rule):
            xyz,_=N.collider_geometry(str(N.RES/'cvx'/(C.CAT.id_to_stem[p]+'.cvx.obj')))
            if abs((xyz@m[:3,:3].T+m[:3,3])[:,1].max())<=1e-5:return True
    return False


def choices(ab):
    yield ab,'forward'
    tr=bricknet.parse_sample(ab).tree
    graph=bricknet.tree_to_graph(tr)
    reversed_text=bricknet.serialize_tree(sample_tree(graph,method='bfs',seed=1))
    if reversed_text==ab:return
    _,m=N.realize_graph(graph)
    _,b=N.realize_graph(bricknet.tree_to_graph(bricknet.parse_sample(reversed_text).tree))
    if m is None or b is None:return
    change=b[0]@np.linalg.inv(m[1])
    if np.allclose(change[1,:3],[0,1,0],atol=1e-6) and np.allclose(change@m[::-1],b,atol=1e-6):
        yield reversed_text,'reversed'


def start(q,model,tok):
    cap=q['caption'];rule=anchor(cap);draw_events=[];probes=[];checks=0;cache={}
    def draw(prefix):
        seed=seed_for(cap,prefix);a=N.proposals(model,tok,cap,prefix,seed)
        draw_events.append(dict(depth=bool(prefix)*1,prefix=prefix,draws=a,seed=seed))
        return a
    def checked(text,parent=None,shift=None):
        nonlocal checks
        if text in cache:return cache[text]
        try:g,delta,why=N.geometry(bricknet.parse_sample(text).tree,parent,shift)
        except FileNotFoundError:g,delta,why=None,None,'missing_geometry'
        if g is not None:
            if checks==12:return None,None
            r=C.stage_receipt(g);checks+=1;why=r[:2]
            if r[0]!='PASS':g=None
        probes.append(dict(text=text,result=why))
        cache[text]=(g,delta)
        return cache[text]
    def complete(a,text,count):
        if a['eos'] or not a['complete']:return False
        parsed=bricknet.parse_sample(text+a['text'])
        return not parsed.error and len(parsed.tree.parts)==count
    roots=list(dict.fromkeys(a['text'] for a in draw('') if complete(a,'',1)))
    def priority(text):
        part=bricknet.parse_sample(text).tree.parts[0]
        return bool(matches(C.CAT.id_to_name[part.part_id],C.CAT.code_to_color.get(part.color,''),rule))
    roots.sort(key=priority,reverse=True)
    chosen=None;fallback=None;one=None
    for root in roots[:2]:
        g,delta=checked(root)
        if g is not None and one is None:one=(root,g,delta,'single')
        if checks>=12:break
        for a in draw(root):
            if not complete(a,root,2):continue
            for program,orientation in choices(root+a['text']):
                text=program.splitlines(keepends=True)[0];pg,shift=checked(text)
                if pg is None:continue
                end,_=checked(program,pg,shift)
                if end is None:continue
                item=(program,end,shift,orientation)
                if fallback is None:fallback=item
                if not rule or on_base(end,rule):
                    chosen=item;break
            if chosen or checks>=12:break
        if chosen or checks>=12:break
    text,g,shift,orientation=chosen or fallback or one or ('',None,None,'empty')
    return dict(program=text,depth=len(g.part_ids) if g is not None else 0,
        grounded=on_base(g,rule),rule=rule,orientation=orientation,first_pair=(fallback[0] if fallback else None),
        first_pair_grounded=bool(fallback and on_base(fallback[1],rule)),
        checks=checks,batches=len(draw_events),events=draw_events,probes=probes),g,shift

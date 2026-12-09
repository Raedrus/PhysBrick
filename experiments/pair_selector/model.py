"""Serving module: score raw captions, prefix graphs and candidate names/poses. No evaluator imports."""
from collections import defaultdict
from functools import lru_cache
import hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from torch import nn
import bricknet
from bricknet.graph import _part_info
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.interface_generation import exposed_ports
from e2brick_plus.physics_bricknet import collider_geometry
from e2brick_plus.semantic import sentence_embeddings

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/thesis_physics/caption_pair_selector'
CAT=bricknet.load_catalog()
def loadfile(name):return json.loads((OUT/name).read_text())
def dump(name,v):(OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def describe(p,c):return CAT.code_to_color.get(c,'')+' '+CAT.id_to_name[p]
def arrkey(m):return tuple(np.rint(np.asarray(m)[:3].ravel()*1e5).astype(int))
def key(a):return (a['p'],a['c'],arrkey(a['sw']),a['f'],a['fc'],arrkey(a['fw']))
def token(a):
    fields=[a['p'],a['c'],arrkey(a['sw']),a['f'],a['fc'],arrkey(a['fw'])]
    return hashlib.sha256(repr(fields).encode()).hexdigest()
def index_bank(bank):
    out=defaultdict(list)
    for ep in bank:
        out[tuple(ep['interface'])].append((ep,np.array(ep['rel']),np.array(ep['nextrel'])))
    return out

def nominate(g,bank,excluded=frozenset()):
    options={}
    for n,h in sorted(exposed_ports(g)):
        info=_part_info(g.part_ids[n]);frame=g.transforms[n]@info.frames[h]
        for e,rel,nextrel in bank.get(tuple(info.conns[h][:3]),()):
            if e['source'] in excluded:continue
            sw=frame@rel
            a=dict(p=e['p'],c=e['c'],f=e['f'],fc=e['fc'],sw=sw,fw=sw@nextrel,n=n,h=h,donor=e['source'])
            options.setdefault(key(a),a)
    return list(options.values())

@lru_cache(maxsize=4096)
def corners(p):
    from itertools import product
    v,_=collider_geometry(str(ROOT/'data/resources/cvx'/(CAT.id_to_stem[p]+'.cvx.obj')))
    return np.array(list(product(*zip(v.min(axis=0),v.max(axis=0)))))
def bounds(p,m):
    v=corners(p)@m[:3,:3].T+m[:3,3]
    return v.min(axis=0),v.max(axis=0)
def overlap(lo,hi,other_lo,other_hi):
    shared=np.maximum(np.minimum(hi,other_hi)-np.maximum(lo,other_lo),0)
    return np.max(shared.prod(axis=-1))/max(1.,np.prod(hi-lo))
def segments(text):
    return list(dict.fromkeys([text]+[s.strip() for s in re.split(r'[.!?;\n]+',text) if len(s.strip())>5]))
def name(p,aliases):
    return CAT.id_to_name[p]+' '+', '.join(aliases.get(str(p),[]))
def texts_needed(queries,bank,aliases,extras=()):
    all_text=set()
    for q in queries:
        all_text.update(segments(q['caption']))
        all_text.update(describe(p,c) for p,c in zip(q['graph']['part_ids'],q['graph']['colors']))
    for a in [*bank,*extras]:
        all_text.update((describe(a['p'],a['c']),describe(a['f'],a['fc']),name(a['f'],aliases)))
    return sorted(all_text)
class Context:
    def __init__(self,g,caption,v,aliases):
        self.g=g;self.caption=caption.lower();self.v=v;self.aliases=aliases
        self.text=v[caption];self.phrases=np.array([v[x] for x in segments(caption)])
        self.lo,self.hi=np.stack([bounds(p,m) for p,m in zip(g.part_ids,g.transforms)]).transpose(1,0,2)
        self.center=(self.lo.min(axis=0)+self.hi.max(axis=0))/2
        self.top=self.lo[:,1].min()
    def vector(self,a):
        p,c,f,fc,n,h=(a[k] for k in ('p','c','f','fc','n','h'));sw=np.asarray(a['sw']);fw=np.asarray(a['fw'])
        ft=self.v[describe(f,fc)];st=self.v[describe(p,c)];role=self.v[name(f,self.aliases)]
        ht=self.v[describe(self.g.part_ids[n],self.g.colors[n])]
        sl,sh=bounds(p,sw);fl,fh=bounds(f,fw);fs=fh-fl;ss=sh-sl
        center=(fl+fh)/2;sc=(sl+sh)/2
        co=CAT.code_to_color.get(fc,'');info=_part_info(p)
        # Continuous pose and overlap measures calculated from the proposal, before simulation.
        return np.asarray([self.text@ft,self.text@role,self.text@st,self.text@ht,
              max(self.phrases@ft),max(self.phrases@role),max(self.phrases@st),
              ft@st,ht@st,co!='' and co in self.caption,fc in self.g.colors,c in self.g.colors,
              p in self.g.part_ids,f in self.g.part_ids,fw[1,1],sw[1,1],
              np.tanh((sc[1]-center[1])/20),np.tanh((self.top-fl[1])/32),
              np.tanh(np.linalg.norm((center-self.center)[[0,2]])/40),
              np.tanh(np.linalg.norm((center-sc)[[0,2]])/24),np.tanh(fs[1]/32),
              np.tanh(max(fs[0],fs[2])/40),np.tanh(ss[1]/32),np.tanh(max(ss[0],ss[2])/40),
              np.tanh(max(fh[1],sh[1],0)/8),overlap(sl,sh,self.lo,self.hi),overlap(fl,fh,self.lo,self.hi),
              overlap(fl,fh,sl[None,:],sh[None,:]),np.tanh(len(info.conns)/12)],dtype=np.float32)
def network(dim):return nn.Sequential(nn.Linear(dim,48),nn.ReLU(),nn.Linear(48,16),nn.ReLU(),nn.Linear(16,1))
def serial(a):return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in a.items()}
def predict():
    import gzip
    queries=loadfile('queries.json')
    assert all(set(q)=={'id','caption','graph'} for q in queries)
    bank=loadfile('bank.json');ck=torch.load(OUT/'selector.pt',map_location='cpu',weights_only=True)
    aliases=ck['aliases'];txt=texts_needed(queries,bank,aliases);vectors=dict(zip(txt,sentence_embeddings(ROOT,txt,device='cpu')))
    model=network(ck['dim']);model.load_state_dict(ck['weights']);model.eval();idx=index_bank(bank)
    with gzip.open(OUT/'sealed.jsonl.gz','wt') as out:
        for q in queries:
            g=graph_from_payload(q['graph']);pool=nominate(g,idx);ctx=Context(g,q['caption'],vectors,aliases)
            if pool:
                x=torch.from_numpy(np.stack([ctx.vector(a) for a in pool]))
                with torch.inference_mode():scores=model((x-ck['mean'])/ck['scale']).flatten().tolist()
            else:scores=[]
            ordered=sorted(range(len(pool)),key=lambda i:(-round(scores[i],8),token(pool[i])))
            print(json.dumps(dict(id=q['id'],pairs=[dict(**serial(pool[i]),score=scores[i]) for i in ordered]),separators=(',',':')),file=out)
    dump('seal.json',{f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in ('queries.json','bank.json','selector.pt','sealed.jsonl.gz')})
if __name__=='__main__':predict()

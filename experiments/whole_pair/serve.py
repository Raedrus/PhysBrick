"""Rank proposed pairs using release caption, installed graph and observable candidate geometry."""
from functools import lru_cache
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import head as H
import model as M
from bricknet.graph import _part_info
from e2brick_plus.connector_learning import mating_class
from scipy.spatial import cKDTree

@lru_cache(1000)
def tree(p):
    info=_part_info(p)
    return cKDTree(info.frames[:,:3,3]) if len(info.conns) else None

@lru_cache(100000)
def connector_features(p,f,pose):
    """Connector origins and axes in the support frame, before any simulation."""
    rel=np.array(pose).reshape(3,4)/100000
    left,right=_part_info(p),_part_info(f);spatial=tree(p)
    if spatial is None or not len(right.conns):return np.zeros(4)
    pts=right.frames[:,:3,3]@rel[:,:3].T+rel[:,3]
    neighbours=spatial.query_ball_point(pts,.15)
    axes=[abs((rel[:,:3]@right.frames[j,:3,1])[1]) for j,near in enumerate(neighbours) for i in near
          if mating_class(left.conns[i],right.conns[j])<5]
    return np.array([bool(axes),min(len(axes),8)/8,min(axes,default=0),max(axes,default=0)])

def features(g,q,opts,emb,aliases):
    if not opts:return np.empty((0,0),np.float32)
    ctx=M.Context(g,q['caption'],emb,aliases);keys=sorted({(a['f'],a['fc']) for a in opts})
    type_features=H.vectors(q['caption'],list(zip(g.part_ids,g.colors)),keys,H.vocab(keys,aliases),emb,aliases)
    types=dict(zip(keys,type_features));rows=[]
    footprint_lo=ctx.lo[:,[0,2]].min(axis=0);footprint_hi=ctx.hi[:,[0,2]].max(axis=0)
    for a in opts:
        sw=np.asarray(a['sw']);fw=np.asarray(a['fw'])
        # Rigid transforms permit the exact inverse rotation by transpose.
        rel=np.empty((3,4));rel[:,:3]=sw[:3,:3].T@fw[:3,:3];rel[:,3]=sw[:3,:3].T@(fw[:3,3]-sw[:3,3])
        cc=connector_features(a['p'],a['f'],M.arrkey(rel))
        fl,fh=M.bounds(a['f'],fw);sl,sh=M.bounds(a['p'],sw)
        outside=np.maximum(np.maximum(footprint_lo-(fl+fh)[[0,2]]/2,(fl+fh)[[0,2]]/2-footprint_hi),0)
        geom=[np.tanh(fh[1]/12),np.tanh(sh[1]/12),np.tanh((sw[1,3]-fw[1,3])/16),
              np.tanh((g.transforms[:,1,3].min()-fw[1,3])/16),np.tanh(outside.max()/16),
              abs(fw[1,1]),abs(sw[1,1]),a['mode']=='original',a['mode']=='recolour',
              a['type_score'],a['placement_score']]
        rows.append(np.concatenate((types[a['f'],a['fc']],ctx.vector(a),cc,geom)))
    return np.asarray(rows,dtype=np.float32)
def network(d):
    return nn.Sequential(nn.Linear(d,48),nn.ReLU(),nn.Linear(48,16),nn.ReLU(),nn.Linear(16,1))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main(folder):
    qs=json.loads((folder/'queries.json').read_text());assert all(set(q)=={'id','graph','caption'} for q in qs)
    cat=json.loads((folder/'catalogue.json').read_text());bank=json.loads((folder/'bank.json').read_text())
    ck=torch.load(folder/'selector.pt',weights_only=True,map_location='cpu')
    oldparts={a['f'] for a in bank};aliases=dict(ck['aliases']);aliases.update({p:v for p,v in cat['aliases'].items() if int(p) not in oldparts})
    keys=sorted({(a['f'],a['fc']) for a in bank}|{(int(p),int(c)) for p,cols in cat['types'].items() for c in cols})
    txt=sorted(set(M.texts_needed(qs,bank,aliases))|H.texts([q['caption'] for q in qs],keys,aliases))
    emb=dict(zip(txt,M.sentence_embeddings(M.ROOT,txt,device='cpu')))
    model=None
    if (folder/'whole.pt').exists():
        ck=torch.load(folder/'whole.pt',weights_only=True,map_location='cpu');model=network(ck['dim']);model.load_state_dict(ck['weights']);model.eval()
    with gzip.open(folder/'sealed.jsonl.gz','rt') as fp, torch.inference_mode():
        records={}
        for q,line in zip(qs,fp,strict=True):
            row=json.loads(line);assert row['id']==q['id']
            x=features(M.graph_from_payload(q['graph']),q,row['pairs'],emb,aliases)
            if model is None:records[q['id']]=x;continue
            scores=model(((torch.from_numpy(x)-ck['mean'])/ck['scale']).clamp(-6,6)).flatten().tolist() if len(x) else []
            records[q['id']]=sorted(range(len(scores)),key=lambda i:(-round(scores[i],7),i))
    if model is None:np.savez_compressed(folder/'features.npz',**records)
    else:
        (folder/'order.json').write_text(json.dumps(records,separators=(',',':')))
        names=['whole.pt','sealed.jsonl.gz','order.json','queries.json']
        (folder/'rank_seal.json').write_text(json.dumps({n:digest(folder/n) for n in names},indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))

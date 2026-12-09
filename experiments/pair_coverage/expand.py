"""Extend a transferred support with a historical colour or a compatible feature connector."""
from collections import defaultdict
from functools import lru_cache
import gzip,hashlib,json
import numpy as np
import torch
from bricknet.graph import _part_info,_EDGE_DT,_edge_matrix
from e2brick_plus.connector_learning import mating_class,FAMILIES
import model as M
import head as H
OUT=M.OUT.parent/'pair_coverage_expansion'

@lru_cache(maxsize=12000)
def joints(p,f):
    a,b=_part_info(p),_part_info(f)
    found=defaultdict(list)
    for i,x in enumerate(a.conns):
        for j,y in enumerate(b.conns):
            cl=mating_class(x,y)
            if cl<5:found[(cl,tuple(x[:3]),tuple(y[:3]))].append((i,j))
    result=[];seen=set()
    for (cl,_,_),ports in sorted(found.items()):
        fam=FAMILIES[cl]
        for idx in np.linspace(0,len(ports)-1,min(4,len(ports)),dtype=int):
            i,j=ports[idx];x=a.conns[i]
            forward=x[0]=='stud' if fam=='stud' else x[1] in ('socket','cross','clip') if fam=='axle' else x[2]=='in'
            row=np.zeros(1,dtype=_EDGE_DT)
            row['family']=fam
            row['a'],row['b'],row['a_conn'],row['b_conn']=(0,1,i,j) if forward else (1,0,j,i)
            for yaw in ((0,np.pi/2) if fam in ('stud','hinge') else (0,)):
                row['yaw']=yaw
                rel=_edge_matrix(row[0],p if forward else f,f if forward else p)
                if not forward:rel=np.linalg.inv(rel)
                key=M.arrkey(rel)
                if key not in seen:result.append(rel);seen.add(key)
    return np.array(result)

def geometric_cost(lo,hi,ctx):
    crossing=np.maximum(hi[:,1],0)
    overlap=np.maximum(np.minimum(hi[:,None],ctx.hi)-np.maximum(lo[:,None],ctx.lo),0).prod(axis=2)
    intersect=overlap.max(axis=1)/np.maximum((hi-lo).prod(axis=1),1.)
    return crossing+25*intersect

def expand(opts, placement, ctx, selected, catalogue):
    known={M.key(a) for a in opts};offers=[];old_by_feature=defaultdict(list);anchors=defaultdict(list);seen=set()
    for i in np.argsort(-np.array(placement),kind='stable'):
        a=opts[i];old_by_feature[a['f']].append(a)
        sig=(a['p'],a['c'],M.arrkey(a['sw']))
        if sig in seen:continue
        seen.add(sig)
        sl,sh=M.bounds(a['p'],a['sw'])
        merit=geometric_cost(sl[None,:],sh[None,:],ctx)[0]
        anchors[a['p']].append((merit,-placement[i],a))
    chosen=[]
    for p,items in sorted(anchors.items(),key=lambda x:min((r[0],r[1]) for r in x[1])):
        for j,row in enumerate(sorted(items,key=lambda r:r[:2])[:3]):chosen.append((j,row[0],row[1],p,row[2]))
    chosen=[v[-1] for v in sorted(chosen,key=lambda v:v[:4])[:48]]
    def add(a,mode):
        sig=M.key(a)
        if sig in known:return False
        known.add(sig);offers.append(dict(**a,mode=mode));return True
    for f,c in selected:
        origin=catalogue['types'].get(str(f),{}).get(str(c))
        if not origin:continue
        number=0
        for a in old_by_feature[f]:
            if a['fc']==c:continue
            number+=add(dict(a,fc=c,feature_source=origin['source']),'recolour')
            if number==16:break
        proposals=[]
        for j,a in enumerate(chosen):
            rels=joints(a['p'],f)
            if len(rels)==0:continue
            fw=a['sw']@rels
            box=M.corners(f)@fw[:,:3,:3].transpose(0,2,1)+fw[:,None,:3,3]
            lo=box.min(axis=1);hi=box.max(axis=1);cost=geometric_cost(lo,hi,ctx)
            sl,sh=M.bounds(a['p'],a['sw'])
            cost+=20*np.maximum(np.minimum(hi,sh)-np.maximum(lo,sl),0).prod(axis=1)/np.maximum((hi-lo).prod(axis=1),1)
            for t,k in enumerate(np.argsort(cost,kind='stable')[:6]):
                proposals.append((cost[k],t,j,k,fw[k]))
        number=0
        for _,_,j,_,fw in sorted(proposals,key=lambda v:v[:4]):
            a=chosen[j]
            number+=add(dict(a,f=f,fc=c,fw=fw,feature_source=origin['source']),'connector')
            if number==32:break
    return offers

def main():
    read=lambda n:json.loads((OUT/n).read_text())
    qs=read('queries.json');cat=read('catalogue.json');bank=read('bank.json')
    assert all(set(q)=={'id','caption','graph'} for q in qs)
    ck=torch.load(OUT/'selector.pt',map_location='cpu',weights_only=True)
    fc=torch.load(OUT/'feature_colour.pt',map_location='cpu',weights_only=True)
    old=set(map(tuple,fc['keys']));assert old=={(a['f'],a['fc']) for a in bank}
    oldparts={p for p,c in old};aliases=dict(ck['aliases'])
    aliases.update({p:v for p,v in cat['aliases'].items() if int(p) not in oldparts})
    keys=sorted(old|{(int(p),int(c)) for p,cols in cat['types'].items() for c in cols})
    vocab=H.vocab(keys,aliases);mapping={k:i for i,k in enumerate(keys)}
    txt=set(M.texts_needed(qs,bank,aliases))|H.texts([q['caption'] for q in qs],keys,aliases)
    txt=sorted(txt);emb=dict(zip(txt,M.sentence_embeddings(M.ROOT,txt,device='cpu')))
    prior=H.network(fc['dim']);prior.load_state_dict(fc['weights']);prior.eval()
    ranker=M.network(ck['dim']);ranker.load_state_dict(ck['weights']);ranker.eval()
    index=M.index_bank(bank)
    def scores(ctx,opts):
        if not opts:return []
        x=torch.from_numpy(np.stack([ctx.vector(a) for a in opts]))
        return ranker((x-ck['mean'])/ck['scale']).flatten().tolist()
    with torch.inference_mode(),gzip.open(OUT/'sealed.jsonl.gz','wt',compresslevel=3) as fp:
        for q in qs:
            g=M.graph_from_payload(q['graph']);caption=q['caption'];ctx=M.Context(g,caption,emb,aliases)
            x=torch.from_numpy(H.vectors(caption,list(zip(g.part_ids,g.colors)),keys,vocab,emb,aliases))
            types=prior((x-fc['mean'])/fc['scale']).flatten().tolist()
            order=sorted(keys,key=lambda k:(-round(types[mapping[k]],8),k))
            selected=order[:32];seen={f for f,c in selected}
            for k in order:
                if k[0] not in seen:selected.append(k);seen.add(k[0])
                if len(selected)>=56:break
            opts=M.nominate(g,index);old_n=len(opts);placement=scores(ctx,opts)
            new=expand(opts,placement,ctx,selected,cat)
            opts.extend(new);placement.extend(scores(ctx,new))
            pairs=[]
            for a,score in zip(opts,placement):
                pair=M.serial(a);pair.update(placement_score=score,type_score=types[mapping[a['f'],a['fc']]])
                pairs.append(pair)
            pairs.sort(key=lambda a:(-round(a['type_score'],8),a['f'],a['fc'],-round(a['placement_score'],8),M.token(a)))
            oldrank=0
            for a in pairs:
                if 'mode' not in a:
                    oldrank+=1;a.update(mode='original',oldrank=oldrank)
            assert oldrank==old_n
            print(json.dumps(dict(id=q['id'],pairs=pairs),separators=(',',':')),file=fp);print(q['id'],old_n,len(new),flush=True)
    (OUT/'seal.json').write_text(json.dumps({n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in
        ('queries.json','bank.json','selector.pt','feature_colour.pt','catalogue.json','sealed.jsonl.gz')},indent=2)+'\n')
if __name__=='__main__':main()

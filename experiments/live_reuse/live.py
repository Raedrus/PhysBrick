"""Execute one reuse-or-native decision. No grading key or source continuation."""
from pathlib import Path
import json,gzip,hashlib
from collections import Counter
import numpy as np
import bricknet
from bricknet.graph import _make_tree_edge
from bricknet.tree import serialize_tree
from bricknet.core import Tree,Part
import collect as C
from run_profile import activate
import caption_generation as native
from e2brick_plus.forest_geometry import edge_keys
ROOT=native.ROOT; IN=Path('/input'); OUT=Path('/out')
def read(n):return json.loads((IN/n).read_text())

def native_extension(text,before,after,shift,parent_id=None):
    """Preserve prefix byte-for-byte; encode only the two lines for the new part."""
    tree=bricknet.parse_sample(text).tree
    last=len(before.part_ids)
    for edge in after.edges:
        a,b=int(edge['a']),int(edge['b'])
        if last not in (a,b):continue
        p=b if a==last else a
        if parent_id is not None and p!=parent_id:continue
        action=_make_tree_edge(edge,p,last,a==p,after.part_ids)
        t=Tree(tree.parts+(Part(after.part_ids[last],after.colors[last]),),tree.edges+(action,))
        two=serialize_tree(t).splitlines(keepends=True)[-2:]
        next_text=text+''.join(two)
        parsed=bricknet.parse_sample(next_text)
        if parsed.error:continue
        live,_,why=native.geometry(parsed.tree,before,shift)
        if (live is not None and live.part_ids==after.part_ids and live.colors==after.colors and
            np.allclose(live.transforms,after.transforms,rtol=0,atol=1e-7) and edge_keys(live)==edge_keys(after)):
            return next_text,live
    return None

def choose(q,g,prefix,shift,opts,features,order,cfg):
    h=cfg['semantic'];x=features[:,h['columns']] if len(opts) else features
    sc=(np.clip((x-h['mean'])/h['scale'],-6,6)@h['weights']+h['intercept']) if len(opts) else []
    present=set(zip(g.part_ids,g.colors));cache={};events=[];counts=Counter()
    for j in order[:cfg['budget']]:
        a=opts[j];ev=dict(index=j,semantic_logit=float(sc[j]));events.append(ev)
        if (a['f'],a['fc']) in present:ev['reason']='already_installed_type';continue
        if sc[j]<cfg['logit_cut']:ev['reason']='below_semantic_cut';continue
        sw=np.asarray(a['sw']);sk=(a['p'],a['c'],tuple(sw.round(7).ravel()))
        if sk not in cache:
            mid=C.reconstruct(g,a['p'],a['c'],sw)
            one=None;program=None
            if mid is not None and list(C.edges_to(mid,len(g.part_ids))):
                counts['support']+=1;one=C.stage_receipt(mid)
                if one[0]=='PASS':program=native_extension(prefix,g,mid,shift)
            cache[sk]=(mid,one,program)
        mid,one,prog=cache[sk];ev['support']=one
        if not prog:ev['reason']='support_physics_contact_or_encoding';continue
        end=C.reconstruct(mid,a['f'],a['fc'],np.asarray(a['fw']))
        if end is None or not any(i==len(g.part_ids) for i,_,_ in C.edges_to(end,len(g.part_ids)+1)):
            ev['reason']='feature_contact';continue
        two=C.stage_receipt(end);counts['feature']+=1;ev['feature']=two
        if two[0]!='PASS':ev['reason']='feature_physics';continue
        nxt=native_extension(prog[0],mid,end,shift,len(g.part_ids))
        if not nxt:ev['reason']='feature_encoding';continue
        # Numerically recheck the graphs decoded from the actual committed text.
        v1=C.stage_receipt(prog[1]);v2=C.stage_receipt(nxt[1])
        counts['encoding_recheck']+=2
        if v1[0]!='PASS' or v2[0]!='PASS':ev['reason']='roundtrip_physics';continue
        ev['reason']='commit';ev['decoded_receipts']=[v1,v2]
        return nxt[0],nxt[1],dict(route='reuse',index=j,rank=len(events),provenance=a['provenance'],events=events,checks=counts)
    return prefix,g,dict(route='defer',events=events,checks=counts)

def main():
    activate(C);native.torch.set_num_threads(2);cfg=read('gate.json')
    paths=[native.local_model(ROOT,n) for n in native.MODELS]
    model=native.AutoModelForCausalLM.from_pretrained(paths[0],local_files_only=True,dtype=native.torch.bfloat16,device_map={'':0}).eval()
    for path in paths[1:]:model=native.PeftModel.from_pretrained(model,path,local_files_only=True).merge_and_unload().eval()
    tokenizer=native.AutoTokenizer.from_pretrained(paths[0],local_files_only=True)
    queries=read('queries.json');orders=read('port_order.json');prefixes=read('prefixes.json')
    with np.load(IN/'features.npz') as xs,gzip.open(IN/'attributed.jsonl.gz','rt') as fp,(OUT/'decisions.jsonl').open('w') as out:
        for q,line in zip(queries,fp,strict=True):
            i=q['id'];assert set(q)=={'id','caption','graph'}
            g=C.graph_from_payload(q['graph']);prefix=prefixes[i];shift=g.transforms[0,:3,3]
            initial,_,why=native.geometry(bricknet.parse_sample(prefix).tree,None,shift)
            assert initial is not None and initial.part_ids==g.part_ids and initial.colors==g.colors and np.allclose(initial.transforms,g.transforms) and edge_keys(initial)==edge_keys(g)
            row=json.loads(line);assert row['id']==i
            text,state,route=choose(q,g,prefix,shift,row['pairs'],xs[i],orders[i],cfg)
            seed=int(hashlib.sha256((q['caption']+prefix).encode()).hexdigest()[:8],16)
            draws=native.proposals(model,tokenizer,q['caption'],text,seed)
            native_state='no_accepted_draw';next_text=text;tries=[]
            for offer in draws:
                if offer['eos']:native_state='eos';break
                if not offer['complete']:tries.append('incomplete');continue
                p=bricknet.parse_sample(text+offer['text'])
                if p.error:tries.append('parse_error');continue
                v,_,why=native.geometry(p.tree,state,shift)
                if v is None:tries.append(why);continue
                r=C.stage_receipt(v);tries.append(r)
                if r[0]=='PASS':native_state='passing_native_move';next_text=text+offer['text'];break
            rec=dict(id=i,**route,input_program=prefix,boundary_program=text,
                     output_program=next_text if route['route']=='defer' else text,
                     native_status=native_state,native_tries=tries,native_batch=draws,seed=seed)
            print(json.dumps(rec),file=out,flush=True);print(i,route['route'],native_state,flush=True)
if __name__=='__main__':main()

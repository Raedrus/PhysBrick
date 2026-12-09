"""Retrieve checked programs, rebind their connectors, and score realised candidate poses."""
from collections import Counter
from functools import lru_cache
import hashlib,json,re
import numpy as np
import bricknet
from bricknet.tree import i2id,id2i
from common import BASE,C,load,save
from geometry_ranker import D,TextEncoder,pose_vector
from experiments.caption_reversal.collection import vertices
from base_rule import anchor,matches
from run_profile import digest

def normalized(v):
    return v/max(np.linalg.norm(v),1e-8)

@lru_cache(maxsize=8192)
def signals(name,colour):
    words=re.findall(r'[a-z]+|\d+x\d+',name)
    tokens=[name,colour,colour+' '+name,*words[:6],*(colour+' '+w for w in words[:2])]
    return [int.from_bytes(hashlib.sha256(t.encode()).digest()[:4],'little')%512 for t in tokens]

def feature(parts):
    v=np.zeros(512,dtype=np.float32)
    for name,colour in parts:np.add.at(v,signals(name,colour),1)
    return normalized(v)

def steps(code):
    lines=code.splitlines(True)
    return [lines[0]]+[''.join(lines[i:i+2]) for i in range(1,len(lines),2)] if lines else []

def part(step):
    return tuple(step.splitlines()[0].split(' ',1)[1].split(' | '))

def train_index():
    assert digest(D/'archive.jsonl')==load(D/'archive_meta.json')['sha256']
    bank=list(map(json.loads,(D/'archive.jsonl').open()))
    old=list(map(json.loads,(BASE/'experience_refit/revised/train.jsonl').open()))
    sources=[dict(**r,complete=True) for r in bank]
    for r in old:
        sources.append(dict(caption=r['caption'],program=r['prefix']+r['completion'],family=r['family'],source=r['source'],complete=False))
    enc=TextEncoder();emb=enc.encode([r['caption'] for r in sources])
    x=np.stack([feature([part(v) for v in steps(r['program'])]) for r in bank])
    y=emb[:len(bank)]
    weights=np.linalg.solve(x.T@x+np.eye(512)*.4,x.T@y).astype('float32')
    save(D/'procedures.json',[{k:r[k] for k in ('program','family','source','caption','complete')} for r in sources])
    np.savez_compressed(D/'index.npz',text=emb,weights=weights)
    save(D/'index_meta.json',{f:digest(D/f) for f in ('index.npz','procedures.json','geometry_weights.npy','archive.jsonl')})

def lamp_clause(caption):
    return next((s for s in re.split(r'[.,;]|\band\b',caption.lower()) if re.search(r'\b(?:headlights?|headlamps?|beacons?|warning lights?|marker lights?|running lamps?)\b',s)),None)

class ExperienceModel:
    def __init__(self):
        meta=load(D/'index_meta.json')
        assert all(digest(D/f)==h for f,h in meta.items())
        self.enc=TextEncoder();self.rows=load(D/'procedures.json')
        self.programs=[steps(r['program']) for r in self.rows]
        self.parts=[[part(a) for a in actions] for actions in self.programs]
        with np.load(D/'index.npz') as z:self.text=z['text'];self.w=z['weights']
        self.pose_w=np.load(D/'geometry_weights.npy')
        self.lamp_training=load(BASE/'caption_reversal/training.json')

    def begin(self,caption):
        self.caption=caption;self.emb=self.enc.encode([caption])[0];self.rule=anchor(caption)
        self.lamp=lamp_clause(caption)
        self.query_pose=self.enc.encode([self.lamp])[0]@self.pose_w if self.lamp else None
        self.sim=self.text@self.emb
        # Use caption and whole-procedure part agreement; retrieved family frequency does not consume slots.
        sim=self.sim[:sum(r['complete'] for r in self.rows)]
        graph_scores=np.array([self.graph_score(v) for v in self.parts[:len(sim)]])
        self.order=np.argsort(-(.74*sim+.26*graph_scores),kind='stable')[:24]
        self.partial=np.argsort(-self.sim[len(sim):],kind='stable')[:160]+len(sim)

    def graph_score(self,parts):
        return float(normalized(feature(parts)@self.w)@self.emb)

    def suggest(self,prefix):
        installed=steps(prefix);parts=[part(s) for s in installed];n=len(parts);out={}
        def put(text,prior,idx,mode):
            prev=out.get(text)
            if prev is None or prior>prev['prior']:
                out[text]=dict(text=text,prior=float(prior),source=self.rows[idx]['source'],mode=mode)
        for j in [*self.order,*self.partial]:
            actions=self.programs[j];donor=self.parts[j];sim=float(self.sim[j])
            if n<len(actions) and actions[:n]==installed and (self.rows[j]['complete'] or n>=2):
                put(actions[n],sim+.10,j,'continue')
            if n and self.rows[j]['complete'] and actions==installed and sim>.75:put('',sim+.14,j,'done')
            if not n:continue
            # Transfer only onto an installed mould with the same connector vocabulary.
            for k in range(1 if self.rows[j]['complete'] else 2,len(actions)):
                if k<len(installed) and actions[:k+1]==installed[:k+1]:continue
                declaration,edge=actions[k].splitlines();tokens=edge.split();host=id2i(tokens[0])
                for h,current in enumerate(parts):
                    if current[0]!=donor[host][0]:continue
                    action=f'{i2id(n)} '+declaration.split(' ',1)[1]+'\n'+' '.join([i2id(h),*tokens[1:]])+'\n'
                    prior=sim-.08+.03*(current==donor[host])
                    put(action,prior,j,'rebind')
        if self.lamp and n and not any(c.startswith('trans ') and '1x1 round' in p for p,c in parts):
            # Previously checked lens programs provide the part declarations and connector actions.
            for r in self.lamp_training:
                h0=r['host'];mount=part(steps(r['prefix'])[h0])[0]
                for h,(p,c) in enumerate(parts):
                    if p!=mount:continue
                    for ch in r['choices'].values():
                        decl,edge=ch['action'].splitlines()
                        action=i2id(n)+' '+decl.split(' ',1)[1]+'\n'+' '.join([i2id(h),*edge.split()[1:]])+'\n'
                        if action not in out:out[action]=dict(text=action,prior=.89,source=r['source'],mode='lens')
        def priority(v):
            if not v['text']:return v['prior']+.12
            p=part(v['text'])
            return v['prior']+.24*self.graph_score(parts+[p])+.10*bool(n==0 and matches(*p,self.rule))
        return sorted(out.values(),key=priority,reverse=True)[:2]

    def rank(self,parts,g,candidates):
        cloud=np.concatenate(vertices(g)) if g is not None and self.lamp else None
        for a in candidates:
            if a.get('stop'):
                a['score']=a['prior']+.1
                continue
            p=part(a['text'])
            value=self.graph_score(parts+[p])
            lamp_score=0.
            if cloud is not None and p[1].startswith('trans ') and '1x1 round' in p[0]:
                lamp_score=float(self.query_pose@pose_vector(a['state'].transforms[-1],cloud))
            a['score']=float(.55*a['prior']+.45*value+.38*lamp_score+.14*bool(not parts and matches(*p,self.rule)))
        return sorted(candidates,key=lambda a:a['score'],reverse=True)
if __name__=='__main__':train_index()

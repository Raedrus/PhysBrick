"""Caption–pose interaction fitted on matched stable actions; evaluation uses realised candidate poses."""
from functools import lru_cache
from pathlib import Path
import random
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from common import BASE,C,activate,load,replay,save
from e2brick_plus.semantic import local_model
from experiments.caption_reversal.collection import find,vertices,signature,MOULDS,COLOURS
from run_profile import digest

D=BASE/'assembly_experience'
class TextEncoder:
    def __init__(self):
        torch.set_num_threads(1)
        p=local_model(C.ROOT,'sentence-transformers/all-MiniLM-L6-v2')
        self.tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
        self.encoder=AutoModel.from_pretrained(p,local_files_only=True).eval()
        self.cache={}
    def encode(self,texts):
        missing=list(dict.fromkeys(t for t in texts if t not in self.cache))
        with torch.inference_mode():
            for j in range(0,len(missing),32):
                keys=missing[j:j+32];inp=self.tok(keys,padding=True,truncation=True,max_length=256,return_tensors='pt')
                mask=inp['attention_mask'][:,:,None]
                emb=(self.encoder(**inp).last_hidden_state*mask).sum(1)/mask.sum(1)
                self.cache.update(zip(keys,torch.nn.functional.normalize(emb).numpy()))
        return np.stack([self.cache[t] for t in texts])

def pose_vector(pose,cloud):
    low=cloud.min(0);high=cloud.max(0)
    relative=(pose[:3,3]-(low+high)/2)/np.maximum(high-low,8.)
    return np.array([pose[1,1],abs(pose[1,1]),relative[1],abs(relative[0]),abs(relative[2])]).clip(-2,2)

def fit():
    activate(C);rows=load(BASE/'caption_reversal/training.json');enc=TextEncoder()
    xx=[]
    for r in rows:
        g,_,_=replay(r['prefix']);cloud=np.concatenate(vertices(g))
        a,b=[pose_vector(np.array(r['choices'][k]['world']),cloud) for k in ('up','side')]
        for cls,delta in [('up',a-b),('side',b-a)]:
            text=enc.encode([r['captions'][cls]])[0]
            xx.append(np.outer(text,delta).ravel())
    x=np.stack(xx);w=x.T@np.linalg.solve(x@x.T+np.eye(len(x))*.25,np.ones(len(x)))
    np.save(D/'geometry_weights.npy',w.reshape(-1,5))
    save(D/'geometry_fit.json',dict(training_families=len(rows),training_hash=digest(BASE/'caption_reversal/training.json'),weights=digest(D/'geometry_weights.npy'),pair_accuracy=float(np.mean(x@w>0))))

def evaluate():
    activate(C);enc=TextEncoder();w=np.load(D/'geometry_weights.npy')
    rows=load(D/'pose/screened.json');out={};seen=set()
    # Withhold even exact installed assemblies across earlier pose/mount tests.
    for r in load(BASE/'caption_reversal/cases.json'):
        g,_,_=replay(r['prefix']);seen.add(signature(g))
    variants=[('Put a warning light on the roof of this vehicle.','Fit the vehicle with a lamp shining out from its side.'),('The chassis needs a rooftop beacon.','The chassis needs a side-facing marker light.')]
    for i,r in enumerate(rows):
        start=load(D/'pose/starts'/(r['id']+'.json'))
        if start['depth']!=2:out[r['id']]=dict(reason='no_start');continue
        got=find(r,start['program'],MOULDS[i%3],COLOURS[(i//3)%3],random.Random(301326+i))
        if not got:out[r['id']]=dict(reason='no_dual_site');continue
        prefix,g,host,proof,choices=got;sig=signature(g)
        if sig in seen:out[r['id']]=dict(reason='duplicate_prefix');continue
        seen.add(sig);cloud=np.concatenate(vertices(g))
        features=np.stack([pose_vector(np.array(choices[k]['world']),cloud) for k in ('up','side')])
        outcomes={}
        for mode,caps in [('paraphrases',variants[i%2]),('role_only',('Add a warning beacon.','Add a headlight.'))]:
            values=enc.encode(caps)@w@features.T
            outcomes[mode]=dict(captions=caps,scores=values.tolist(),both=bool(values[0,0]>values[0,1] and values[1,1]>values[1,0]))
        out[r['id']]=dict(prefix=prefix,host=int(host),choices=choices,receipts=proof,outcomes=outcomes)
    save(D/'pose/results.json',out)
if __name__=='__main__':fit();evaluate()

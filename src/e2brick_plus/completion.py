"""Caption-clause progress and typed-interface-conditioned future value.

All image/endpoint features are observed after independent prefix acceptance.
Future labels come only from actual registered TRAIN continuation rollouts.
"""
from pathlib import Path
import re,time
import numpy as np
import torch
from torch import nn
from .dataset import graph_fingerprint
from .semantic import VisualQuality,render_graph
from .interface_generation import exposed_ports


def caption_clauses(caption):
    pieces=re.split(r'(?<=[.!?;])\s+|,\s+(?=(?:with|featuring|while|and|including)\b)',caption.strip())
    result=[]
    for text in pieces:
        words=text.strip(' ,.;').split()
        for start in range(0,len(words),32):
            value=' '.join(words[start:start+32])
            if value:result.append(value)
    if not result:raise ValueError('empty caption')
    while len(result)>8:
        i=min(range(len(result)-1),key=lambda j:len(result[j])+len(result[j+1]))
        result[i:i+2]=[result[i]+' '+result[i+1]]
    return result


def balanced_score(logits):
    values=np.asarray(logits,dtype=float)
    return float(np.exp(-np.logaddexp(0,-values).mean()))


class ClauseVisual:
    def __init__(self,root,run,cases):
        self.root,self.run=Path(root),Path(run);tick=time.monotonic();self.vision=VisualQuality(root)
        self.text={};self.text_np={};self.cache={};self.images={};self.calls=[];self.truncation=[]
        for row in cases:
            sid=row['case']['source_id'];texts=[row['caption']]+row['clauses']
            features=self.vision.text_features(texts);self.text[sid]=features;self.text_np[sid]=features[1:].float().cpu().numpy()
            lengths=[len(x) for x in self.vision.processor.tokenizer(texts,add_special_tokens=True,truncation=False)['input_ids']]
            self.truncation.append({'source_id':sid,'text_tokens_before_truncation':lengths,'truncated_queries':[j for j,n in enumerate(lengths) if n>64]})
        self.setup_seconds=time.monotonic()-tick

    def score(self,g,sid):
        key=(graph_fingerprint(g),sid)
        if key in self.cache:
            r=self.cache[key];self.calls.append({'cache_hit':True,'seconds':0.,'cold_seconds':r['cold_seconds']});return r
        tick=time.monotonic();paths=render_graph(g,self.root/'data/resources',self.run/'renders'/key[0],views=8)
        with torch.inference_mode():
            image=self.vision.image_features(paths);logits=(image@self.text[sid].T*self.vision.model.logit_scale.exp()+self.vision.model.logit_bias).float().cpu().numpy()
            mean=torch.nn.functional.normalize(image.mean(0),dim=-1).float().cpu().numpy()
        elapsed=time.monotonic()-tick;maximum=logits.max(0);prob=1/(1+np.exp(-np.clip(maximum,-40,40)))
        r={'graph_sha256':key[0],'holistic':float(prob[0]),'clauses':prob[1:].tolist(),'clause_logits':maximum[1:].tolist(),
           'balanced':balanced_score(maximum[1:]),'weakest':float(prob[1:].min()),'cold_seconds':elapsed}
        self.cache[key]=r;self.images[key[0]]=mean;self.calls.append({'cache_hit':False,'seconds':elapsed,'cold_seconds':elapsed});return r


class TypedContext:
    """Pool actual exposed port embeddings and their world-frame geometry."""
    def __init__(self,checkpoint):
        from .program_learning import FrozenPartBank
        self.bank=FrozenPartBank(checkpoint,'cpu');self.cache={}

    def encode(self,g):
        from bricknet.graph import _part_info
        digest=graph_fingerprint(g)
        if digest in self.cache:return self.cache[digest]
        ports=exposed_ports(g)
        if len(ports)>32:ports=[ports[int(i)] for i in np.linspace(0,len(ports)-1,32)]
        if ports:
            values=np.asarray(self.bank.get([(g.part_ids[n],p) for n,p in ports]));emb=np.r_[values.mean(0),values.max(0)]
            points=np.asarray([(g.transforms[n]@_part_info(g.part_ids[n]).frames[p])[:3,3]/100 for n,p in ports])
        else:emb=np.zeros(256);points=np.zeros((1,3))
        pose=g.transforms[:,:3,3]/100
        stats=np.r_[points.mean(0),points.std(0),points.min(0),points.max(0),pose.mean(0),np.ptp(pose,axis=0),
                    len(g.part_ids)/32,len(g.components)/32,len(g.edges)/64,len(ports)/32]
        out=np.r_[emb,stats].astype(np.float32);assert out.shape==(278,)
        self.cache[digest]=out;return out


def observed_input(parent,endpoint,sid,visual,typed):
    p=visual.score(parent,sid);q=visual.score(endpoint,sid)
    return {'clauses':visual.text_np[sid].astype(np.float32),
        'images':np.stack([visual.images[p['graph_sha256']],visual.images[q['graph_sha256']]]).astype(np.float32),
        'typed':np.r_[typed.encode(parent),typed.encode(endpoint)].astype(np.float32),
        'progress':np.asarray([p['clause_logits'],q['clause_logits']],np.float32).T/10}


class ClauseFutureNetwork(nn.Module):
    def __init__(self,width=96,heads=4,layers=2,dropout=.1):
        super().__init__();self.clause=nn.Linear(768,width);self.image=nn.Linear(768,width);self.typed=nn.Linear(556,width)
        self.progress=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,width))
        block=nn.TransformerEncoderLayer(width,heads,width*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1));nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
    def forward(self,clauses,images,typed,progress,mask):
        x=self.clause(clauses)+self.progress(progress)
        context=torch.cat([self.image(images),self.typed(typed)[:,None]],1)
        values=self.encoder(torch.cat([x,context],1),src_key_padding_mask=torch.cat([~mask,torch.zeros((len(mask),3),dtype=torch.bool,device=mask.device)],1))
        return self.output(values[:,:clauses.shape[1]]).squeeze(-1)


def collate(rows,device='cpu'):
    width=max(len(r['clauses']) for r in rows);n=len(rows)
    c=np.zeros((n,width,768),np.float32);p=np.zeros((n,width,2),np.float32);mask=np.zeros((n,width),bool)
    for i,r in enumerate(rows):k=len(r['clauses']);c[i,:k]=r['clauses'];p[i,:k]=r['progress'];mask[i,:k]=True
    return tuple(torch.as_tensor(v,device=device) for v in (c,np.stack([r['images'] for r in rows]),np.stack([r['typed'] for r in rows]),p,mask))


class CompletionEnsemble:
    def __init__(self,run):
        from .stage9_io import read
        self.members=[];self.scale=read(Path(run)/'SUMMARY.json')['target_scale']
        for seed in (0,1,2):
            s=torch.load(Path(run)/f'completion_seed_{seed}.pt',map_location='cpu',weights_only=True)
            model=ClauseFutureNetwork(**s['model_args']);model.load_state_dict(s['state_dict']);self.members.append(model.eval())
    def forecast(self,rows):
        batch=collate(rows)
        with torch.inference_mode():values=[m(*batch).numpy()*self.scale for m in self.members]
        a=np.mean(values,axis=0)
        return [a[i,:len(row['clauses'])] for i,row in enumerate(rows)]

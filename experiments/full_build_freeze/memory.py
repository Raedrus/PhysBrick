"""In-process adapter for the frozen nomination, ranking and commit modules."""
import json
import sys

import numpy as np
import torch

import expand
import head as H
import model as M
import serve
import live
from lineage import index, bind

sys.path.insert(0, str(M.ROOT/'experiments'))
from viable_type.score import rank_family as type_order
from port_reuse.score import rank_family as port_order

BASE=M.OUT.parent
load=lambda p:json.loads(p.read_text())


class Memory:
    def __init__(self):
        self.bank=load(M.OUT/'bank.json')
        self.ck=torch.load(M.OUT/'selector.pt',map_location='cpu',weights_only=True)
        self.fc=torch.load(BASE/'feature_colour_selector/feature_colour.pt',map_location='cpu',weights_only=True)
        self.cat=load(BASE/'pair_coverage_expansion/catalogue.json')
        self.ranker=M.network(self.ck['dim']);self.ranker.load_state_dict(self.ck['weights']);self.ranker.eval()
        self.prior=H.network(self.fc['dim']);self.prior.load_state_dict(self.fc['weights']);self.prior.eval()
        old=set(map(tuple,self.fc['keys']))
        self.aliases=dict(self.ck['aliases'])
        self.aliases.update({p:v for p,v in self.cat['aliases'].items() if int(p) not in {f for f,c in old}})
        self.keys=sorted(old|{(int(p),int(c)) for p,cols in self.cat['types'].items() for c in cols})
        self.vocab=H.vocab(self.keys,self.aliases)
        self.bank_index=M.index_bank(self.bank)
        self.lineage=index(load(BASE/'port_reuse/memory.json')['procedures'])
        self.type_model=load(BASE/'viable_type/model.json');self.port_model=load(BASE/'port_reuse/model.json')
        self.gate=load(BASE/'pair_commit/pair_gate.json')
        self.gate['semantic']['columns']=list(range(len(self.gate['semantic']['weights'])))
        self.emb={}
        self.embed(M.texts_needed([],self.bank,self.aliases)+list(H.texts([],self.keys,self.aliases)))

    def embed(self,text):
        missing=sorted(set(text)-self.emb.keys())
        if missing:self.emb.update(zip(missing,M.sentence_embeddings(M.ROOT,missing,device='cpu'),strict=True))

    @torch.inference_mode()
    def shortlist(self,g,caption):
        q=dict(graph=live.C.graph_payload(g),caption=caption)
        self.embed(M.texts_needed([q],[],self.aliases)+H.pieces(caption))
        ctx=M.Context(g,caption,self.emb,self.aliases)
        x=torch.from_numpy(H.vectors(caption,list(zip(g.part_ids,g.colors)),self.keys,self.vocab,self.emb,self.aliases))
        ts=self.prior((x-self.fc['mean'])/self.fc['scale']).flatten().tolist()
        scores=dict(zip(self.keys,ts))
        order=sorted(self.keys,key=lambda k:(-round(scores[k],8),k))
        selected=order[:32];seen={f for f,c in selected}
        for k in order:
            if k[0] not in seen:selected.append(k);seen.add(k[0])
            if len(selected)>=56:break
        def placement(opts):
            if not opts:return []
            x=torch.from_numpy(np.stack([ctx.vector(a) for a in opts]))
            return self.ranker((x-self.ck['mean'])/self.ck['scale']).flatten().tolist()
        opts=M.nominate(g,self.bank_index)
        ps=placement(opts);new=expand.expand(opts,ps,ctx,selected,self.cat)
        opts.extend(new);ps.extend(placement(new))
        pairs=[dict(**M.serial(a),placement_score=s,type_score=scores[a['f'],a['fc']]) for a,s in zip(opts,ps,strict=True)]
        pairs.sort(key=lambda a:(-round(a['type_score'],8),a['f'],a['fc'],-round(a['placement_score'],8),M.token(a)))
        count=0
        for a in pairs:
            if 'mode' not in a:
                count+=1;a.update(mode='original',oldrank=count)
        pairs=bind(g,pairs,self.lineage)
        raw=serve.features(g,q,pairs,self.emb,self.aliases)
        ids=[(a['f'],a['fc']) for a in pairs]
        ranked,frame=port_order(pairs,raw,type_order(raw,ids,self.type_model),q['graph'],self.port_model)
        selected=ranked[:16]
        aug=np.array([np.r_[raw[i],frame.geometry(pairs[i])] for i in selected])
        return [pairs[i] for i in selected],aug,selected

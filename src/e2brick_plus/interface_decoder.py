"""Stage13: individual exposed-interface and clause-status soft-prefix decoder.

The Stage11 language adapter and Stage6 connector encoder are frozen parents.
Only the new projector and new LoRA are optimized. No reference graph is an
inference input. World frames stay in the observed assembly's fixed frame.
"""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from .dataset import graph_fingerprint
from .interface_generation import exposed_ports


class InterfaceFeatures:
    def __init__(self, checkpoint, maximum_ports=32):
        from .program_learning import FrozenPartBank
        self.bank=FrozenPartBank(checkpoint,'cpu');self.maximum_ports=maximum_ports;self.cache={}

    def encode(self,g,sid,visual):
        from bricknet.graph import _part_info
        digest=graph_fingerprint(g)
        if digest not in self.cache:
            ports=exposed_ports(g);total=len(ports)
            if total>self.maximum_ports:
                ports=[ports[int(i)] for i in np.linspace(0,total-1,self.maximum_ports)]
            if ports:
                emb=np.asarray(self.bank.get([(g.part_ids[n],p) for n,p in ports]))
                frames=np.asarray([g.transforms[n]@_part_info(g.part_ids[n]).frames[p] for n,p in ports])
                geo=np.concatenate([frames[:,:3,3]/100,frames[:,:3,:3].reshape(-1,9),
                                    np.asarray([(n/32,p/64) for n,p in ports])],axis=1)
                values=np.concatenate([emb,geo],axis=1).astype(np.float32)
            else:values=np.zeros((0,142),np.float32)
            self.cache[digest]=(values,ports,total)
        values,ports,total=self.cache[digest];quality=visual.score(g,sid)
        logits=np.asarray(quality['clause_logits'],np.float32)
        return {'ports':values.copy(),'clauses':np.column_stack([visual.text_np[sid],logits/10,
                  1/(1+np.exp(-np.clip(logits,-40,40)))]).astype(np.float32),
                'image':visual.images[digest].copy(),'port_ids':[list(p) for p in ports],
                'total_exposed_ports':total,'graph_sha256':digest}


class InterfaceProjector(nn.Module):
    def __init__(self,hidden_size=1024,width=192):
        super().__init__()
        def projection(dim):return nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,hidden_size))
        self.ports=projection(142);self.clauses=projection(770);self.image=projection(768)
        self.kind_embedding=nn.Parameter(torch.zeros(3,hidden_size))
        # Small soft prompts preserve the frozen decoder's initial embedding scale.
        for p in (self.ports[-1],self.clauses[-1],self.image[-1]):
            nn.init.normal_(p.weight,std=.001);nn.init.zeros_(p.bias)

    def forward(self,features,device=None):
        device=device or self.kind_embedding.device
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        image=self.image(tensor(features['image'])[None])+self.kind_embedding[0]
        clauses=self.clauses(tensor(features['clauses']))+self.kind_embedding[1]
        ports=self.ports(tensor(features['ports']))+self.kind_embedding[2]
        return torch.cat([image,clauses,ports],dim=0)


def load_interface_decoder(root,parent_adapter,checkpoint=None,train=False,seed=13):
    from peft import PeftModel,LoraConfig,get_peft_model
    from .prefix_decoder import load_decoder
    torch.manual_seed(seed)
    model,tok=load_decoder(root,parent_adapter)
    hidden=model.config.hidden_size
    projector=InterfaceProjector(hidden).to('cuda')
    if checkpoint:
        state=torch.load(Path(checkpoint)/'projector.pt',map_location='cuda',weights_only=True)
        projector.load_state_dict(state['state_dict'])
        if train:model=PeftModel.from_pretrained(model,Path(checkpoint)/'adapter',is_trainable=True,local_files_only=True)
        else:model=PeftModel.from_pretrained(model,Path(checkpoint)/'adapter',local_files_only=True).merge_and_unload()
    elif train:
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads();model.config.use_cache=False;model.train();projector.train()
    else:model.eval();projector.eval()
    return model,tok,projector


def supervised_logits(model,projector,tok,text,target,features):
    ids=tok.encode(text+target,add_special_tokens=False);start=len(tok.encode(text,add_special_tokens=False))
    # Prompt ends in newline, so the target's node boundary remains intact.
    assert ids[:start]==tok.encode(text,add_special_tokens=False)
    core=model.get_base_model() if hasattr(model,'get_base_model') else model
    token=torch.as_tensor([ids],device='cuda');soft=projector(features).to(core.dtype)
    embeds=torch.cat([soft[None],core.get_input_embeddings()(token)],dim=1)
    hidden=core.model(inputs_embeds=embeds,use_cache=False).last_hidden_state
    logits=core.lm_head(hidden[0,len(soft)+start-1:-1]).float()
    return logits,token[0,start:]


def nucleus_sample(logits,temperature,top_p):
    sorted_logits,order=torch.sort(logits.float()/temperature,descending=True,dim=-1)
    probs=sorted_logits.softmax(-1);remove=probs.cumsum(-1)-probs>top_p
    sorted_logits=sorted_logits.masked_fill(remove,float('-inf'))
    pick=torch.multinomial(sorted_logits.softmax(-1),1)
    return order.gather(1,pick).squeeze(1)


def generate_interface_programs(model,tok,projector,features,prompt,cfg,seed):
    """Explicit KV-cache decoding: soft tokens consume positions, never output IDs."""
    torch.manual_seed(seed);p=tok.encode(prompt,add_special_tokens=False)
    n=cfg['samples_per_decision'];tick=time.monotonic()
    core=model.get_base_model() if hasattr(model,'get_base_model') else model
    with torch.inference_mode():
        soft=projector(features).to(core.dtype) if projector is not None else torch.empty((0,core.config.hidden_size),device='cuda',dtype=core.dtype)
        if len(soft)+len(p)+cfg['max_new_tokens']>cfg['max_context_tokens']:
            return [],{'status':'CONTEXT_OVERFLOW','seconds':0.,'prompt_tokens':len(p),'soft_tokens':len(soft)}
        ids=torch.as_tensor([p]*n,device='cuda')
        embeds=torch.cat([soft[None].expand(n,-1,-1),core.get_input_embeddings()(ids)],dim=1)
        result=model(inputs_embeds=embeds,use_cache=True,logits_to_keep=1)
        cache=result.past_key_values;logits=result.logits[:,-1];sequences=[[] for _ in range(n)];done=[False]*n
        for step in range(cfg['max_new_tokens']):
            next_ids=nucleus_sample(logits,cfg['temperature'],cfg['top_p'])
            for i,token in enumerate(next_ids.tolist()):
                if done[i]:next_ids[i]=tok.eos_token_id;continue
                if token==tok.eos_token_id:done[i]=True;continue
                sequences[i].append(token)
                text=tok.decode(sequences[i],skip_special_tokens=True)
                if text.endswith('END\n') or text.endswith('STOP\n'):done[i]=True
            if all(done):break
            result=model(input_ids=next_ids[:,None],past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=result.past_key_values;logits=result.logits[:,-1]
    torch.cuda.synchronize()
    return [{'text':tok.decode(v,skip_special_tokens=True),'tokens':len(v),'natural_or_control_EOS':done[i]} for i,v in enumerate(sequences)],{
        'status':'GENERATED','seconds':time.monotonic()-tick,'prompt_tokens':len(p),'soft_tokens':len(soft),
        'generated_tokens':sum(map(len,sequences)),'typed_ports_consumed':len(features['ports']) if features is not None else 0,
        'clauses_consumed':len(features['clauses']) if features is not None else 0}

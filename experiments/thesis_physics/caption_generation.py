"""Matched, caption-only BrickNet generation with geometry or fixed-floor physics selection."""
from dataclasses import replace
import json
import lzma
import os
from pathlib import Path
import time

import bricknet
import numpy as np
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

from e2brick_plus.articulated_physics import check_articulated_realization
from e2brick_plus.backend import check_collision, realize_graph, validate_graph
from e2brick_plus.decisions import seat_once
from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.physics_bricknet import collider_geometry
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.semantic import local_model
from e2brick_plus.thesis_physics import ROOT, thesis_profile
from recorded_paths import path_steps

RES=ROOT/'data/resources'
CASES={61:'mailbox',148:'microscope',163:'wheel',184:'flower'}
SEEDS=(41,42)
WIDTH=4
LIMIT=8
MODELS=('Qwen/Qwen3-0.6B','kulits/BrickNet-0.6B-PT','kulits/BrickNet-0.6B-SFT')


class PartBoundary(StoppingCriteria):
    def __init__(self,start,nl,lines):
        self.start,self.nl,self.lines=start,nl,lines

    def __call__(self,input_ids,scores,**kwargs):
        return (input_ids[:,self.start:]==self.nl).sum(dim=1)>=self.lines


def captions():
    reg=ROOT/'data/manifests/sft_registration/source_groups.jsonl'
    targets={r['caption_rows'][0]:r['raw_source_id'] for r in map(json.loads,reg.open())
             if r['development_split']=='TRAIN' and r['raw_source_id'] in CASES}
    out={}
    with lzma.open(ROOT/'data/raw/bricknet_release/captions_sft.jsonl.xz','rt') as stream:
        for i,line in enumerate(stream):
            if i in targets:
                row=json.loads(line)
                assert row['id']==targets[i]
                out[row['id']]=row['caption']
            if i>=max(targets):break
    assert set(out)==set(CASES)
    return out


def proposals(model,tok,caption,prefix,seed,*,width=WIDTH,lines=None):
    nl=tok.encode('\n',add_special_tokens=False)[0]
    ids=tok.encode(caption,add_special_tokens=False)+[nl]+tok.encode(prefix,add_special_tokens=False)
    inp=torch.tensor([ids]*width,device=model.device)
    lines=(2 if prefix else 1) if lines is None else lines
    torch.manual_seed(seed)
    with torch.inference_mode():
        sampled=model.generate(inp,attention_mask=torch.ones_like(inp),do_sample=True,max_new_tokens=80,
                               top_k=20,top_p=.95,temperature=1.,pad_token_id=tok.eos_token_id,
                               stopping_criteria=[PartBoundary(len(ids),nl,lines)])
    result=[]
    for seq in sampled[:,len(ids):].tolist():
        end=seq.index(tok.eos_token_id) if tok.eos_token_id in seq else len(seq)
        text=tok.decode(seq[:end],skip_special_tokens=True)
        terminal=end==0
        complete=text.count('\n')>=lines
        chunk='\n'.join(text.split('\n')[:lines])+'\n' if complete else text
        result.append(dict(text=chunk,eos=terminal,complete=complete))
    return result


def geometry(tree,parent,shift):
    path=bricknet.tree_to_graph(tree)
    pose,mats=realize_graph(path)
    if mats is None:return None,shift,pose.reason
    if shift is None:
        seated,_=seat_once(replace(path,transforms=mats),RES)
        shift=seated.transforms[0,:3,3]-mats[0,:3,3]
    mats[:,:3,3]+=shift
    if parent is not None and not np.allclose(mats[:-1],parent.transforms,atol=1e-8,rtol=0):
        return None,shift,'installed_pose_changed'
    inferred=bricknet.parse_ldr(bricknet.graph_to_ldr(replace(path,transforms=mats)))
    if (inferred.part_ids!=path.part_ids or not np.allclose(inferred.transforms,mats,atol=1e-6,rtol=0)
        or not edge_keys(path)<=edge_keys(inferred) or (parent is not None and not edge_keys(parent)<=edge_keys(inferred))):
        return None,shift,'connector_reconstruction'
    g=replace(inferred,transforms=mats)
    for gate in (validate_graph(g),check_articulated_realization(g,mats)):
        if gate.status!='PASS':return None,shift,gate.reason
    for pid,m in zip(g.part_ids,mats):
        stem=bricknet.load_catalog().id_to_stem[pid]
        vertices,_=collider_geometry(str(RES/'cvx'/(stem+'.cvx.obj')))
        if (vertices@m[:3,:3].T+m[:3,3])[:,1].max()*.0004>1e-7:
            return None,shift,'ground_plane_penetration'
    collision=check_collision(g.part_ids,mats,RES)
    return (g,shift,'PASS') if collision.status=='PASS' else (None,shift,collision.reason)


def run_trial(cid,caption,arm,seed,pool,profile):
    prefix=''; parent=shift=None; history=[];tokens_time=checks_time=0.; end='part_limit'
    for depth in range(LIMIT):
        offers,dt=pool(caption,prefix,seed*100000+cid*100+depth)
        tokens_time+=dt
        log=dict(offers=offers,decisions=[]);history.append(log)
        success=False
        for offer in offers:
            t=time.perf_counter()
            if offer['eos']:
                if prefix:end='natural_eos';log['decisions'].append('stop');break
                log['decisions'].append('empty');continue
            if not offer['complete']:
                log['decisions'].append('incomplete_proposal');continue
            parsed=bricknet.parse_sample(prefix+offer['text'])
            if parsed.error or len(parsed.tree.parts)!=depth+1:
                log['decisions'].append('parse_error');continue
            g,delta,reason=geometry(parsed.tree,parent,shift)
            if g is not None and arm=='physics':
                r=evaluate(g,RES,profile)
                reason='PASS' if r['status']=='PASS' else r['status']+'/'+r['reason']
            checks_time+=time.perf_counter()-t
            log['decisions'].append(reason)
            if reason=='PASS':
                parent,shift,prefix=g,delta,prefix+offer['text']
                success=True;break
        if end=='natural_eos':break
        if not success:end='pool_exhausted';break
    replay=[]; parts=[]
    if prefix:
        tree=bricknet.parse_sample(prefix).tree
        cat=bricknet.load_catalog()
        parts=[(cat.id_to_name[p.part_id],cat.code_to_color[p.color]) for p in tree.parts]
        _,steps=path_steps(tree,profile)
        replay=[(s['status'],s['reason']) for s in steps]
        if arm=='physics':assert all(s[0]=='PASS' for s in replay)
    return dict(source=cid,arm=arm,seed=seed,caption=caption,parts=parts,path=prefix,
                replay=replay,end=end,history=history,sampled_pool_seconds=tokens_time,gate_seconds=checks_time)


def main():
    os.environ.setdefault('BRICKNET_DATA',str(RES))
    torch.set_num_threads(2)
    directory=ROOT/'outputs/thesis_physics/caption_generation'
    directory.mkdir(exist_ok=True)
    cases=captions()
    config={**thesis_profile(),'ground_seating_mode':'maintain_world_floor'}
    config_model=[str(local_model(ROOT,s).relative_to(ROOT)) for s in MODELS]
    protocol=dict(captions=cases,models=config_model,seeds=SEEDS,batch_per_step=WIDTH,max_parts=LIMIT,
                  starts='empty',order='first admissible proposal; model EOS allowed',
                  gates=['geometry','geometry + nominal v3 gravity'],physics_profile=config)
    (directory/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    model=AutoModelForCausalLM.from_pretrained(ROOT/config_model[0],local_files_only=True,
                      dtype=torch.bfloat16,device_map={'':0}).eval()
    for adapter in config_model[1:]:
        model=PeftModel.from_pretrained(model,ROOT/adapter,local_files_only=True).merge_and_unload().eval()
    tok=AutoTokenizer.from_pretrained(ROOT/config_model[0],local_files_only=True)
    cache={}
    def pool(caption,prefix,seed):
        key=(caption,prefix,seed)
        if key not in cache:
            start=time.perf_counter()
            out=proposals(model,tok,caption,prefix,seed)
            cache[key]=(out,time.perf_counter()-start)
        return cache[key]
    for cid,caption in cases.items():
        for seed in SEEDS:
            for arm in ('geometry','physics'):
                r=run_trial(cid,caption,arm,seed,pool,config)
                (directory/f'{cid}_{seed}_{arm}.json').write_text(json.dumps(r,indent=2)+'\n')
                print(cid,seed,arm,len(r['parts']),r['end'],r['parts'],flush=True)


if __name__=='__main__':
    main()

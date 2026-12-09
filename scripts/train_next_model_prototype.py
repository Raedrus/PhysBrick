#!/usr/bin/env python3
"""Fit and verify the bounded next-model prototype using TRAIN inputs."""
from collections import Counter
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

from stage15_common import ROOT, read, sha, connector
from stage16_v4_contract import digest, retained
from future_options_discover import atomic_dump, config, decoding, state_profile
from pair_future_options import bind
from collect_next_model_prototype import PILOT, CORRECTED, PROTOCOL
from e2brick_plus.adaptive_construction import pair_boundaries
from e2brick_plus.decisions import graph_from_payload, graph_payload, subgraph
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.geometry_decoder import GeometryFeatures, load_geometry_decoder, save_geometry_decoder, supervised_logits
from e2brick_plus.next_model import DecisionModel, Inputs, NextConstruction, OldDecision, conditioned_prompt, realize_candidate
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.geometry_generation import generate_geometry_programs
from bricknet.tree import i2id

RESOURCES = ROOT/'data/resources'


def natural_episodes():
    bank = {}
    for r in read(CORRECTED/'CORRECTED_TRAIN_EPISODES.json'):
        provenance = r['provenance']
        raw = Path(provenance['path'])
        assert r['split']=='TRAIN' and sha(raw)==provenance['sha256']
        attempted = read(raw)['operation_trace'][provenance['check_id']]
        bank[r['id']] = dict(r, attempt_graph=attempted['endpoint'])
    return bank


def prepare(run, inputs, memory):
    prepared, diagnostics, teachers, utility, excluded = [], [], [], [], Counter()

    def group(identifier,current,protected,caption,episode,mechanics,options,
              *, kind,expected=None, diagnostic=False, condition='selected'):
        if len(options)<2:
            excluded[f'{kind}/no_common_pair'] += 1
            return
        current = graph_from_payload(current)
        data = []
        for action in options:
            representation = realize_candidate(current,action['program'],action['cut'],
                                               len(protected['part_ids']),RESOURCES,
                                               action.get('synthetic_END',False))
            assert graph_payload(representation.endpoint)==action['geometry']
            rich = inputs.prepare(current,caption,episode,representation,mechanics)
            old = OldDecision.features(current,representation,len(protected['part_ids']),caption)
            data.append({'id':action['id'],'gain':action['gain'],'physical':action.get('physical'),
                         'candidate':representation,'rich':rich,'old':old})
        item = dict(id=identifier,kind=kind,condition=condition,expected=expected,episode=episode,
                    caption=caption,current=current,protected=protected,mechanics=mechanics,data=data)
        (diagnostics if diagnostic else prepared).append(item)

    for fixture in read(run/'FIXTURES.json'):
        args = (fixture['id'],fixture['current'],fixture['protected'],fixture['caption'])
        scenario = [(fixture['episode'],fixture['candidates'],'selected')]
        if fixture['kind']=='episode':
            neutral = [dict(a,gain=.5,physical=None) for a in fixture['candidates']]
            scenario += [(None,neutral,'absent'),(fixture['irrelevant'],neutral,'irrelevant')]
            if not fixture['diagnostic']:
                before = graph_from_payload(fixture['current'])
                for e,v in ((fixture['episode'],fixture['utility_target']),(fixture['irrelevant'],0.)):
                    utility.append((inputs.prepare(before,fixture['caption'],e,mechanics=fixture['mechanics']),v))
        for ep, options, condition in scenario:
            if fixture['kind']=='episode' and condition in ('selected','irrelevant'):
                options = [dict(o) for o in options]
            group(*args,ep,fixture['mechanics'],options,kind=fixture['kind'],
                  expected=fixture['expected'] if condition=='selected' else None,
                  diagnostic=fixture['diagnostic'],condition=condition)

    for path in sorted(run.glob('TRAIN_FORK_*.json')):
        fork = read(path)
        row = fork['row']
        sid = row['case']['source_id']
        assert row['case']['split']=='TRAIN'
        mechanics = fork['arms']['no_episode']['continue']['initial_check']['receipt']
        current = graph_from_payload(fork['fork'])
        for role,arms in fork['arms'].items():
            ep = memory[fork['episode_ids'][role]] if role!='no_episode' else None
            gain = fork['utility'][role]['gain']
            if ep is not None and gain is not None:
                utility.append((inputs.prepare(current,row['caption'],ep,mechanics=mechanics),gain))
            options = []
            for mode,branch in arms.items():
                if not branch['commits'] or branch['termination']=='BUDGET':
                    excluded[f'natural/{mode}/{branch["termination"]}'] += 1
                    continue
                c = branch['commits'][0]
                cut = len(c['removal_check_ids'])
                if mode=='restore' and not cut:
                    excluded['natural/unexecuted_restore'] += 1
                    continue
                retained(row['parent'],c['endpoint'])
                assert all(branch['operation_trace'][i]['status']=='PASS' and branch['operation_trace'][i]['installed']
                           for i in c['removal_check_ids']+c['check_ids'])
                option = {'id':mode,'program':c['program'],'cut':cut,'geometry':c['endpoint'],
                          'gain':branch['final_proxy']['balanced']-branch['initial_proxy']['balanced'],
                          'physical':None,'synthetic_END':c['synthetic_END']}
                options.append(option)
                if ep and cut:
                    teachers.append(dict(source=sid,episode=ep,option=option,row=row,receipt=str(path),
                                         role=role,first_check_ids=c['check_ids'],
                                         removal_check_ids=c['removal_check_ids'],fork=fork['fork']))
            group(f'{sid}:{role}',fork['fork'],row['parent'],row['caption'],ep,mechanics,options,kind='natural')
    return prepared,diagnostics,teachers,utility,excluded


def loss(scores, example, device):
    proxy = torch.stack([p for p,_ in scores])
    physical = torch.stack([q for _,q in scores])
    target = torch.tensor([a['gain'] for a in example],device=device)
    value = F.mse_loss(proxy,target)
    diff = target[:,None]-target[None]
    pairs = diff.abs()>.01
    if pairs.any():
        score_diff = proxy[:,None]-proxy[None]
        value = value + F.softplus(-score_diff[pairs]*diff[pairs].sign()*4.).mean()
    valid = [i for i,a in enumerate(example) if a['physical'] is not None]
    if valid:
        physical_target = torch.tensor([example[i]['physical'] for i in valid],dtype=torch.float32,device=device)
        value = value + .35*F.binary_cross_entropy_with_logits(physical[valid],physical_target)
    return value


def fit_decisions(run, spec, width, examples, utility):
    seed = spec['seed']
    torch.manual_seed(seed)
    device = 'cuda'
    models = {'relational':DecisionModel(width).to(device),'pooled':DecisionModel(width,pooled=True).to(device),
              'old':OldDecision(len(examples[0]['data'][0]['old'])).to(device)}
    authored = [d for d in examples if d['kind']!='natural']
    natural = [d for d in examples if d['kind']=='natural']
    if not natural:
        raise ValueError('no same-fork TRAIN pairs')
    for name,model in models.items():
        rng = random.Random(seed)
        opt = torch.optim.AdamW(model.parameters(),lr=.0018)
        logs = []
        for step in range(spec['relational']['decision_updates']):
            batch = [rng.choice(authored), rng.choice(authored), rng.choice(authored), rng.choice(natural)]
            opt.zero_grad(set_to_none=True)
            cache = {}
            terms = []
            for d in batch:
                pair = [model(a['old']) if name=='old' else model(a['rich'],cache=cache) for a in d['data']]
                terms.append(loss(pair,d['data'],device))
            if name!='old':
                for pack,val in rng.sample(utility,min(4,len(utility))):
                    diff = model(pack,utility=True,cache=cache)-val
                    terms.append(.5*diff.square())
            else:
                rng.sample(utility,min(4,len(utility)))  # keep the common schedule across arms
            objective = torch.stack(terms).mean()
            assert torch.isfinite(objective)
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(grad) and grad>0
            opt.step()
            logs.append({'step':step+1,'loss':float(objective.detach()),'grad_l2':float(grad),
                         'groups':[d['id']+':'+d['condition'] for d in batch]})
        model.eval()
        atomic_dump(run/f'{name}_DECISION_FIT.json',logs)
        print('DECISION',name,'loss',logs[0]['loss'],logs[-1]['loss'],flush=True)
    torch.save({'text_width':width,'old_width':len(examples[0]['data'][0]['old']),
                'weights':{k:m.state_dict() for k,m in models.items()}},run/'decision.pt')
    return models


def opaque_inputs(d,a):
    rich = a['rich']
    return {'caption_tokens':rich['caption'][0],
            'caption_embedding_sha256':sha256(rich['caption'][1].numpy().tobytes()).hexdigest(),
            'episode_tokens':None if rich['episode'] is None else rich['episode'][0],
            'episode_id':rich['episode_id'],'graphs':[
                {'role':kind,'graph':f['graph_sha256'],'selected_entities':f['selected_entities'],
                 'site':f['site'],'body_rows':len(f['nodes']),'port_rows':len(f['ports']),
                 'affected_ports':f['affected_ports']} for kind,f in rich['graphs']],
            'mechanics':rich['mechanics'],'operation':rich['operation'].tolist(),'cut':rich['cut']}


def decisions(diagnostics,models):
    results = []
    with torch.inference_mode():
        for d in diagnostics:
            value = {'id':d['id'],'kind':d['kind'],'condition':d['condition'],'caption':d['caption'],
                     'episode_id':None if d['episode'] is None else d['episode']['id'],'expected':d['expected'],
                     'candidate_order':[a['id'] for a in d['data']], 'candidates':[
                         {'program':a['candidate'].program,'cut':a['candidate'].cut,
                          'input_binding':opaque_inputs(d,a)} for a in d['data']]}
            for name,model in models.items():
                cache = {}
                values = [model(a['old']) if name=='old' else model(a['rich'],cache=cache) for a in d['data']]
                values = [(float(rank),float(phys.sigmoid())) for rank,phys in values]
                delta = values[0][0]-values[1][0]
                winner = 'TIE' if abs(delta)<.02 else d['data'][int(delta<0)]['id']
                value[name] = {'scores':[p for p,q in values],'physical':[q for p,q in values],
                               'ordering':winner,'correct':None if d['expected'] is None else winner==d['expected']}
            results.append(value)
    return results


def fit_native(run,spec,registry,teachers,geom,shared):
    torch.manual_seed(spec['seed'])
    decoder,tok = load_geometry_decoder(ROOT,Path(registry['parent']),train=True,injection_layers=1)
    decoder.encoder = shared
    decoder.encoder.requires_grad_(False)
    decoder.set_lora_trainable(True)
    opt = torch.optim.AdamW([p for p in decoder.parameters() if p.requires_grad],lr=2e-4)
    replay = Path(registry['assets'])/'TRAIN_examples.jsonl'
    with replay.open() as f:
        structural = []
        seen = set()
        for line in f:
            row = json.loads(line)
            if row['target']!='STOP\n' and row['group_id'] not in seen:
                assert row['split']=='TRAIN'
                structural.append(row)
                seen.add(row['group_id'])
            if len(structural)==spec['relational']['native_updates']:
                break
    assert teachers, 'no executed episode-conditioned repair target'
    receipts = []
    for step,other in enumerate(structural):
        opt.zero_grad(set_to_none=True)
        item = teachers[step%len(teachers)]
        row, ep, option = item['row'],item['episode'],item['option']
        start = graph_from_payload(item['fork'])
        c = realize_candidate(start,option['program'],option['cut'],4,RESOURCES,option['synthetic_END'])
        prompt = conditioned_prompt(c.base,row['caption'],ep,c.site,c.cut,2)
        scores,targets = supervised_logits(decoder,tok,prompt,c.program,geom.encode(c.base))
        loss1 = F.cross_entropy(scores,targets)
        previous, ids = supervised_logits(decoder,tok,other['prompt'],other['target'],
                                          geom.encode(graph_from_payload(other['parent_graph'])))
        loss2 = F.cross_entropy(previous,ids)
        objective = loss1 + .5*loss2
        assert torch.isfinite(objective)
        objective.backward()
        trainable = [x for x in decoder.parameters() if x.requires_grad]
        grad = torch.nn.utils.clip_grad_norm_(trainable,1.)
        assert torch.isfinite(grad) and grad>0
        opt.step()
        receipts.append({'step':step+1,'source_id':item['source'],'structural_replay_source':other['source_id'],
                 'loss':float(objective.detach()),'grad_l2':float(grad),'episode_id':ep['id'],'cut':c.cut,
                 'site':c.site,'original_caption':row['caption'],'prompt':prompt,
                 'prompt_ids':tok.encode(prompt,add_special_tokens=False),'target_ids':targets.tolist(),
                 'target':c.program,'synthetic_END':c.synthetic_end,'receipt':item['receipt'],
                 'removal_check_ids':item['removal_check_ids'],'addition_check_ids':item['first_check_ids']})
    save_geometry_decoder(decoder,run/'native')
    atomic_dump(run/'NATIVE_CONSUMED.json',receipts)
    print('NATIVE',len(receipts),'verified episode repair targets consumed',flush=True)
    decoder.eval()
    return decoder,tok


class TrialProxy:
    """Authored runtime verification receipt. Proxy values have fixture scope."""
    def __init__(self):
        self.calls = []
    def score(self, graph, source):
        self.calls.append({'cold_seconds':0., 'seconds':0.,'first_in_trial':False})
        return {'balanced':len(graph.part_ids)/48.,'scope':'authored construction trace length'}


def runtime(run, models, inputs, decoder, tok, geom, diagnostics):
    profile = state_profile(PILOT,read(PILOT/'inputs/protocol.json'))
    checker = lambda graph:evaluate(graph,RESOURCES,profile)
    p = read(PILOT/'inputs/protocol.json')
    decode = dict(decoding(p),samples_per_decision=3,max_new_tokens=100)
    cfg = dict(config(p),maximum_decisions=1)
    d = next(r for r in diagnostics if r['kind']=='episode' and r['condition']=='selected')
    other = next(r for r in diagnostics if r['id']==d['id'] and r['condition']=='irrelevant')
    row = {'case':{'source_id':d['id'],'split':'AUTHORED','group_id':d['id']},'caption':d['caption']}
    candidates = [a['candidate'] for a in d['data']]
    protected = graph_from_payload(d['protected'])

    def complete(base,row,ep,candidate,seed):
        prompt = conditioned_prompt(base,row['caption'],ep,candidate.site,candidate.cut,2)
        prefix = i2id(len(base.part_ids))
        samples,meta = generate_geometry_programs(decoder,tok,geom.encode(base),prompt+prefix,decode,seed)
        programs = [v for sample in samples for v in pair_boundaries(prefix+sample['text'],2)]
        return programs, dict(meta,prompt=prompt,token_ids=tok.encode(prompt+prefix,add_special_tokens=False),
                              generated_programs=programs,samples=samples)

    def normal_pool(current,row,ep,seed):
        samples, attempted, count = [], [], 0
        for cut in range(min(2,len(current.part_ids)-4)+1):
            base = subgraph(current,range(len(current.part_ids)-cut)) if cut else current
            caption = row['caption']
            instruction = conditioned_prompt(base,caption,ep,None,cut,2).replace('EDIT fresh ground','PROPOSE an attachment')
            prefix = i2id(len(base.part_ids))
            values, meta = generate_geometry_programs(decoder,tok,geom.encode(base),
                                                       instruction+prefix,decode,seed)
            count += meta['generated_tokens']
            entry = {'cut':cut,'prompt':instruction,'model':meta,'rejected':[]}
            attempted.append(entry)
            for value in values:
                for b in pair_boundaries(prefix+value['text'],2):
                    try:
                        samples.append(realize_candidate(current,b['text'],cut,4,RESOURCES,b['synthetic_END']))
                    except (ValueError,TypeError,KeyError,IndexError) as exc:
                        entry['rejected'].append(str(exc))
        return samples,{'generated_tokens':count,'attempted':attempted,'mode':'native_proposal_pool'}

    combined = {}
    for role, pool, force in (
        ('fixed_common',lambda g,r,e,s:(candidates,{'mode':'fixed native programs'}),...),
        ('native_generated',normal_pool,...),
        ('forced_repair_roundtrip',lambda g,r,e,s:([candidates[1]],{'mode':'registered single repair'}),d['episode']),
    ):
        loop = NextConstruction(ROOT,cfg,TrialProxy(),sampler=None,checker=checker)
        loop.reset(checks=48,wall=120)
        result = loop.construct_ranked(protected,d['current'],row,[18029],pool,models['relational'],inputs,
                                      [d['episode'],other['episode']],complete,fixed_episode=force)
        retained(d['protected'],result['final_graph'])
        if role=='forced_repair_roundtrip':
            assert result['commits'] and result['commits'][0]['removal_check_ids']
        atomic_dump(run/f'RUNTIME_{role}.json',result)
        combined[role] = {'termination':result['termination'],'commits':len(result['commits']),
                          'removals':sum(len(r['removal_check_ids']) for r in result['commits']),
                          'episode':result['events'][0]['episode'] if result['events'] else None,
                          'from': [d['installed_from'] for e in result['events'] for d in e['completions']
                                   if 'installed_from' in d]}
    return combined


def main(run):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    tick=time.monotonic()
    spec = read(PROTOCOL)
    registry = read(PILOT/'registered_manifest.json')
    primary = read(PILOT/'GAIN_MODELS.json')
    shared_paths = [Path(primary[k]['path']) for k in primary if k.startswith('edit_mlp')]
    paths = [Path(__file__),PROTOCOL,run/'FIXTURES.json',connector(),
             ROOT/'docs/E2BRICK_PLUS_NEXT_MODEL_PLAN.md',ROOT/'src/e2brick_plus/next_model.py',
             ROOT/'scripts/next_model_fixtures.py',
             Path(registry['parent'])/'adapter_model.safetensors',
             *sorted(run.glob('TRAIN_FORK_*.json')), *shared_paths,
             CORRECTED/'CORRECTED_TRAIN_EPISODES.json']
    bind(run,'PROTOTYPE',paths,{'scope':spec,'stage16':read(ROOT/'outputs/stage16/V4_MAIN_LATEST.json'),
         'calibration':'catalog_only_mechanics_with_legacy_fallback',
         'author_diagnostics':'offset 8, TRAIN development fixtures held out from fitting',
         'loss':'Proxy MSE, same-fork pairwise logistic, masked later-attachment BCE, utility regression',
         'native':'One reader; frozen shared relational weights during native LoRA/reader updates'})
    geom = GeometryFeatures(connector(),RESOURCES,maximum_ports=spec['records']['maximum_fixture_ports_per_graph'])
    language,tok = load_decoder(ROOT,Path(registry['parent']))
    inputs = Inputs(language,tok,geom)
    memory = natural_episodes()
    prepared, diagnostics, teachers,utility,excluded = prepare(run,inputs,memory)
    width = language.config.hidden_size
    models = fit_decisions(run,spec,width,prepared,utility)
    results = decisions(diagnostics,models)
    archive = torch.load(run/'decision.pt',weights_only=True,map_location='cuda')
    models2 = {'relational':DecisionModel(width).cuda(),'pooled':DecisionModel(width,pooled=True).cuda(),
               'old':OldDecision(archive['old_width']).cuda()}
    for key,m in models2.items():
        m.load_state_dict(archive['weights'][key])
        m.eval()
    assert results == decisions(diagnostics,models2)
    atomic_dump(run/'MATCHED_SCORES.json',results)
    atomic_dump(run/'COMMON_CANDIDATES.json',[{'id':d['id'],'kind':d['kind'],'condition':d['condition'],
          'caption':d['caption'],'source_fork':graph_payload(d['current']),
          'candidates':[{'id':a['id'],'program':a['candidate'].program,'cut':a['candidate'].cut,
                        'gain':a['gain'],'physical':a['physical'],'input':opaque_inputs(d,a)} for a in d['data']]}
          for d in prepared+diagnostics])
    native,tok2 = fit_native(run,spec,registry,teachers,geom,models['relational'].graph)
    # Reload non-merged to check exact native teacher logits before runtime.
    item = teachers[0]
    graph = graph_from_payload(item['fork'])
    c = realize_candidate(graph,item['option']['program'],item['option']['cut'],4,RESOURCES)
    prompt = conditioned_prompt(c.base,item['row']['caption'],item['episode'],c.site,c.cut,2)
    with torch.no_grad():
        before,_ = supervised_logits(native,tok2,prompt,c.program,geom.encode(c.base))
    del native
    gc.collect()
    torch.cuda.empty_cache()
    reloaded,tok2 = load_geometry_decoder(ROOT,Path(registry['parent']),checkpoint=run/'native',train=True)
    reloaded.eval()
    with torch.no_grad():
        after,_ = supervised_logits(reloaded,tok2,prompt,c.program,geom.encode(c.base))
    reload_max = float((before-after).abs().max())
    assert reload_max==0.
    tested = runtime(run,models2,inputs,reloaded,tok2,geom,diagnostics)
    atomic_dump(run/'PROTOTYPE_SUMMARY.json',
                {'status':'TRAIN_PROTOTYPE_COMPLETE','fit_groups':dict(Counter(d['kind'] for d in prepared)),
                 'diagnostic_groups':len(diagnostics),'natural_episode_repair_targets':len(teachers),
                 'utility_rows':len(utility),'masked_natural_later_physics':True,'exclusions':dict(excluded),
                 'decision_reload_exact':True,'native_reload_logit_max_abs':reload_max,'runtime':tested,
                 'seconds':time.monotonic()-tick,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
                 'artifacts':{str(path.relative_to(run)):sha(path) for path in
                    [run/'decision.pt',run/'native/geometry.pt',run/'native/adapter/adapter_model.safetensors',
                     run/'MATCHED_SCORES.json',run/'NATIVE_CONSUMED.json']},
                 'fresh_heldout_evaluation':'NOT_RUN','full_training':'NOT_RUN'})
    print('PROTOTYPE_COMPLETE',tested,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

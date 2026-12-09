"""Fit the bounded revision on registered TRAIN forks and disjoint authored layouts."""
from collections import Counter,defaultdict
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F
from stage15_common import ROOT,read,sha,connector
from stage16_v4_contract import retained
from future_options_discover import atomic_dump,state_profile
from pair_future_options import bind
from collect_next_model_refinement import SPEC,PILOT,CORRECTED
from next_model_refinement_cases import build_cases,RESOURCES
from train_next_model_prototype import prepare, natural_episodes, loss, decisions
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.geometry_decoder import GeometryFeatures,load_geometry_decoder,save_geometry_decoder,supervised_logits
from e2brick_plus.next_model import Inputs,OldDecision,conditioned_prompt,history_text
from e2brick_plus.refined_decision import GroundedDecision,instruction_swap_loss
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.future_mechanics import evaluate

class MatchedInputs(Inputs):
    def prepare(self,graph,caption,episode,candidate=None,mechanics=None):
        value=super().prepare(graph,caption,episode,candidate,mechanics)
        if episode and 'matched_history' in episode:
            value['episode']=self.text(episode['matched_history'])
        return value

def match_histories(fixtures,tokenizer):
    from audit_next_model_prototype import pad_history
    grouped=defaultdict(list)
    for f in fixtures:
        if f['kind']=='transfer' and f['episode']:
            grouped[f['id'].rsplit('_',1)[0]].append(f['episode'])
    for pair in grouped.values():
        assert len(pair)==2 and pair[0].keys()==pair[1].keys()
        histories=[]
        for e in pair:
            # Attach the later cap's verdict to its own phase. The preceding edit itself passed.
            later=e['ordinary_followup']
            repaired=e['repaired_followup']
            histories.append(history_text(e)+
                f"\nRequested yellow cap after the ordinary edit: {later['status']} {later['reason']}."
                f" After the repair: {repaired['status']} {repaired['reason']}.")
        n=max(len(tokenizer.encode(h,add_special_tokens=False)) for h in histories)
        for e,h in zip(pair,histories):
            e['matched_history']=pad_history(h,n,tokenizer)
            assert len(tokenizer.encode(e['matched_history'],add_special_tokens=False))==n

def score(model,name,entry,cache):
    return [model(a['old']) if name=='old' else model(a['rich'],cache=cache) for a in entry['data']]

def fit_rankers(run,spec,examples,utility,width):
    torch.manual_seed(spec['seed'])
    models={name:GroundedDecision(width,pooled=name=='pooled').cuda() for name in ('relational','pooled')}
    models['old']=OldDecision(len(examples[0]['data'][0]['old'])).cuda()
    text_pairs=defaultdict(dict)
    for d in examples:
        if d['kind']=='text':
            text_pairs[d['id'].split('_')[0]][d['expected']]=d
    pairs=list(text_pairs.values())
    for pair in pairs:
        a,b=pair['left'],pair['right']
        assert [v['candidate'].program for v in a['data']]==[v['candidate'].program for v in b['data']]
        assert a['data'][0]['rich']['graphs'][0][1]['graph_sha256']==b['data'][0]['rich']['graphs'][0][1]['graph_sha256']
    groups={k:[d for d in examples if d['kind']==k] for k in ('natural','support','transfer')}
    for name,model in models.items():
        rng=random.Random(spec['seed'])
        opt=torch.optim.AdamW(model.parameters(),lr=.0007)
        log=[]
        for step in range(spec['ranking_updates']):
            pair=rng.choice(pairs)
            group=[pair['left'],pair['right'],*[rng.choice(v) for v in groups.values()]]
            sampled=rng.sample(utility,min(4,len(utility)))
            opt.zero_grad(set_to_none=True)
            cache={}
            predictions=[score(model,name,d,cache) for d in group]
            base_loss=torch.stack([loss(pred,d['data'],'cuda') for pred,d in zip(predictions,group)]).mean()
            swap=instruction_swap_loss(*[torch.stack([v[0] for v in pred]) for pred in predictions[:2]])
            objective=base_loss+swap
            if name!='old' and sampled:
                objective+=.25*torch.stack([(model(x,utility=True,cache=cache)-y).square() for x,y in sampled]).mean()
            assert torch.isfinite(objective)
            objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(groups=[d['id'] for d in group],swap=float(swap.detach()),objective=float(objective.detach()),gradient=float(norm)))
        model.eval()
        atomic_dump(run/f'{name}_fit.json',log)
        print('Fit',name,'last loss',log[-1]['objective'],flush=True)
    torch.save(dict(width=width,old_width=len(examples[0]['data'][0]['old']),weights={k:m.state_dict() for k,m in models.items()}),run/'decision.pt')
    return models

def natural_targets(run,margin):
    """Positive decision-aligned examples require an observed advantage over a distinct alternative."""
    winners,syntax,audit=[],[],[]
    memory=natural_episodes()
    for path in sorted(run.glob('TRAIN_FORK_*.json')):
        fork=read(path)
        for role,arms in fork['arms'].items():
            episode=memory.get(fork['episode_ids'][role])
            choices=[]
            for op,branch in arms.items():
                if not branch['commits'] or branch['termination']=='BUDGET':
                    continue
                c=branch['commits'][0]
                if op=='restore' and not c['removal_check_ids']:
                    continue
                for i in c['removal_check_ids']+c['check_ids']:
                    rec=branch['operation_trace'][i]
                    assert rec['status']=='PASS' and rec['installed']
                retained(fork['row']['parent'],c['endpoint'])
                ex=dict(source=fork['row']['case']['source_id'],role=role,operation=op,program=c['program'],
                        cut=len(c['removal_check_ids']),site=c['site'],base=c['generation_parent'],
                        caption=fork['row']['caption'],episode=episode,score=branch['final_proxy']['balanced'],
                        receipt=path.name,checks=c['removal_check_ids']+c['check_ids'])
                if ex['cut'] and episode:
                    syntax.append(ex)
                choices.append(ex)
            choices.sort(key=lambda t:-t['score'])
            margin_observed=None
            if choices:
                winner=choices[0]
                competitors=[v for v in choices[1:] if (v['cut'],v['program'])!=(winner['cut'],winner['program'])]
                # Duplicate first actions with differing futures do not resolve a conflicting label.
                same=[v['score'] for v in choices if (v['cut'],v['program'])==(winner['cut'],winner['program'])]
                if competitors:
                    margin_observed=min(same)-max(v['score'] for v in competitors)
                if margin_observed is not None and margin_observed>margin:
                    winners.append(winner)
            audit.append(dict(source=fork['row']['case']['source_id'],role=role,margin=margin_observed,
                              winner=choices[0]['operation'] if margin_observed is not None and margin_observed>margin else None,
                              alternatives=[{k:t[k] for k in ('operation','cut','program','score','checks')} for t in choices]))
    return winners,syntax,audit

def prompt_for(graph,caption,ep,site,cut,mode):
    prompt=conditioned_prompt(graph,caption,ep,None if mode=='propose' else site,cut,2)
    if ep and 'matched_history' in ep:
        prompt=prompt.replace(history_text(ep),ep['matched_history'],1)
    if mode=='propose':
        return prompt.replace('EDIT fresh ground','PROPOSE an attachment')
    if mode=='syntax':
        prompt='Execute the specified restoration as an instruction.\n'+prompt
    return prompt

def cycle(items,count,rng):
    if not items:
        raise ValueError('empty training stream')
    result=[]
    while len(result)<count:
        block=list(items)
        rng.shuffle(block)
        result.extend(block)
    return result[:count]

def fit_decoder(run,spec,reg,examples,geom,shared):
    from e2brick_plus.decisions import graph_payload
    n=spec['native_updates']
    rng=random.Random(spec['seed'])
    natural,syntax,audit=natural_targets(run,spec['natural_preference_margin'])
    atomic_dump(run/'WINNER_AUDIT.json',audit)
    authored=[]
    for g in examples:
        if g['kind']=='natural':
            continue
        for a in g['data']:
            if a['gain']==1.:
                c=a['candidate']
                authored.append(dict(source=g['id'],episode=g['episode'],operation=a['id'],program=c.program,
                    cut=c.cut,site=c.site,base=graph_payload(c.base),caption=g['caption'],receipt='FIXTURES.json'))
    schedules=[cycle(stream,n,rng) for stream in (authored,natural,syntax)]
    with (Path(reg['assets'])/'TRAIN_examples.jsonl').open() as f:
        import json
        structural=[]
        seen=set()
        for line in f:
            item=json.loads(line)
            if item['group_id'] not in seen and item['target']!='STOP\n':
                assert item['split']=='TRAIN'
                structural.append(item)
                seen.add(item['group_id'])
            if len(structural)==n: break
    assert len(structural)==n
    decoder,tok=load_geometry_decoder(ROOT,Path(reg['parent']),train=True,injection_layers=1,seed=spec['seed'])
    decoder.encoder=shared
    decoder.encoder.requires_grad_(False)
    decoder.set_lora_trainable(True)
    opt=torch.optim.AdamW([p for p in decoder.parameters() if p.requires_grad],lr=.00015)
    rows=[]
    for step,replay in enumerate(structural):
        opt.zero_grad(set_to_none=True)
        for j,stream in enumerate(('authored_winner','natural_winner','conditional_syntax','structural')):
            mode=('propose' if (step+j)%2==0 else 'complete') if j<2 else ('syntax' if j==2 else 'replay')
            if j==2 and step%4: continue
            if j==3:
                program,prompt=replay['target'],replay['prompt']
                base=graph_from_payload(replay['parent_graph'])
                log=dict(source=replay['source_id'],episode=None,cut=None,receipt='TRAIN_examples.jsonl')
            else:
                item=schedules[j][step];base=graph_from_payload(item['base'])
                prompt=prompt_for(base,item['caption'],item['episode'],item['site'],item['cut'],mode)
                program=item['program']
                log={k:item[k] for k in ('source','receipt','cut','operation')}
                log['episode']=item['episode']['id'] if item['episode'] else None
                if log['episode']: assert 'Past goal:' in prompt
            logits,ids=supervised_logits(decoder,tok,prompt,program,geom.encode(base))
            ce=F.cross_entropy(logits,ids)
            assert torch.isfinite(ce)
            (ce*(.1 if j==2 else .5 if j==3 else 1.)).backward()
            rows.append(dict(step=step+1,stream=stream,mode=mode,target=program,prompt=prompt,target_ids=ids.tolist(),loss=float(ce.detach()),**log))
        torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    save_geometry_decoder(decoder,run/'native')
    atomic_dump(run/'DECODER_CONSUMED.json',rows)
    return decoder.eval(),tok

def main(run):
    spec,reg=read(SPEC),read(PILOT/'registered_manifest.json')
    torch.set_num_threads(2)
    torch.manual_seed(spec['seed'])
    profile=state_profile(PILOT,read(PILOT/'inputs/protocol.json'))
    checker=lambda g:evaluate(g,RESOURCES,profile)
    paths=sorted(run.glob('TRAIN_FORK_*.json'))
    assert len(paths)==len(read(run/'COLLECTION_REGISTRATION.json')['sources'])
    fixtures=build_cases(spec,checker)
    geom=GeometryFeatures(connector(),RESOURCES,maximum_ports=40)
    lang,tok=load_decoder(ROOT,Path(reg['parent']))
    match_histories(fixtures,tok)
    atomic_dump(run/'FIXTURES.json',fixtures)
    bind(run,'REFINEMENT_FIT',[SPEC,Path(__file__),ROOT/'scripts/next_model_refinement_cases.py',
         ROOT/'src/e2brick_plus/refined_decision.py',ROOT/'src/e2brick_plus/next_model.py',
         ROOT/'scripts/evaluate_next_model_refinement.py',ROOT/'scripts/train_next_model_prototype.py',
         connector(),Path(reg['parent'])/'adapter_model.safetensors',
         run/'COLLECTION_REGISTRATION.json',run/'FIXTURES.json',CORRECTED/'CORRECTED_TRAIN_EPISODES.json',*paths],
         {'diagnostic_layouts':spec['diagnostic_layouts'],'authored_utility_labels':0})
    inputs=MatchedInputs(lang,tok,geom)
    groups,diagnostics,_,utility,excluded=prepare(run,inputs,natural_episodes())
    models=fit_rankers(run,spec,groups,utility,lang.config.hidden_size)
    scores=decisions(diagnostics,models)
    archived=torch.load(run/'decision.pt',map_location='cpu',weights_only=True)
    fresh={k:(OldDecision(archived['old_width']) if k=='old' else GroundedDecision(archived['width'],pooled=k=='pooled')).cuda().eval() for k in models}
    for k,m in fresh.items():
        m.load_state_dict(archived['weights'][k],strict=True)
    assert decisions(diagnostics,fresh)==scores
    models=fresh
    atomic_dump(run/'DIRECTIONAL.json',scores)
    native,tok=fit_decoder(run,spec,reg,groups,geom,models['relational'].graph)
    # Replay the same native input on both sides of checkpoint serialization.
    test=groups[0]
    candidate=test['data'][0]['candidate']
    prompt=prompt_for(candidate.base,test['caption'],test['episode'],candidate.site,candidate.cut,'complete')
    with torch.inference_mode():
        before,_=supervised_logits(native,tok,prompt,candidate.program,geom.encode(candidate.base))
    del native
    restored,tok=load_geometry_decoder(ROOT,Path(reg['parent']),checkpoint=run/'native',train=True)
    native=restored.eval()
    with torch.inference_mode():
        after,_=supervised_logits(native,tok,prompt,candidate.program,geom.encode(candidate.base))
    reload_error=float((before-after).abs().max())
    assert reload_error<1e-5,reload_error
    atomic_dump(run/'CHECKPOINT_VERIFICATION.json',dict(decision_scores_exact=True,native_reload_max_logit_error=reload_error))
    print('Finished native fitting',flush=True)
    from evaluate_next_model_refinement import evaluate_live
    evaluate_live(run,spec,fixtures,models['relational'],inputs,native,tok,geom,checker)
    atomic_dump(run/'FIT_COMPLETE.json',dict(checkpoint=sha(run/'decision.pt'),sources=len(paths),
                training_groups=Counter(g['kind'] for g in groups),utility_rows=len(utility),excluded=excluded,
                full_training='NOT_RUN',fresh_DEV='NOT_RUN'))
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

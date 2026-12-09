"""Measure goal-preserving candidate availability and selection for actual native pools."""
from collections import defaultdict
from pathlib import Path
import sys

import torch
from bricknet.tree import i2id
from stage15_common import ROOT,read,connector,sha
from collect_next_model_refinement import PILOT,SPEC
from future_options_discover import atomic_dump,config,decoding,state_profile
from train_next_model_prototype import TrialProxy
from next_model_refinement_cases import check_followup,RESOURCES
from e2brick_plus.decisions import graph_from_payload,subgraph
from e2brick_plus.geometry_generation import generate_geometry_programs
from e2brick_plus.next_model import NextConstruction,realize_candidate,OldDecision
from e2brick_plus.adaptive_construction import pair_boundaries
from e2brick_plus.geometry_decoder import load_geometry_decoder,GeometryFeatures
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.refined_decision import GroundedDecision

def evaluate_live(run,spec,fixtures,model,inputs,decoder,tok,geom,checker):
    from train_next_model_refinement import prompt_for
    pilot=read(PILOT/'inputs/protocol.json')
    decode=dict(decoding(pilot),samples_per_decision=spec['pool_samples_per_cut'],max_new_tokens=100)
    destination=run/'runtime'
    destination.mkdir(exist_ok=True)
    summaries=[]
    for f in fixtures:
        if not(f['diagnostic'] and f['kind']=='transfer' and f['context']=='related'): continue
        requested='left' if f['layout']%2==0 else 'right'
        if f['requested']!=requested:continue
        identifier=f['id'].rsplit('_',1)[0]
        alt=next(v['episode'] for v in fixtures if v['id']==identifier+'_control')
        contexts={'auto':..., 'related':f['episode'], 'control':alt,'none':None}
        current=graph_from_payload(f['current'])
        protected=graph_from_payload(f['protected'])
        row={'caption':f['caption'],'case':{'source_id':identifier,'group_id':identifier,'split':'AUTHORED_DIAGNOSTIC'}}
        for seed in spec['runtime_seeds']:
            for name,forced in contexts.items():
                path=destination/f'{identifier}_{seed}_{name}.json'
                if path.is_file():
                    summaries.append(read(path)['measurement'])
                    continue
                def sample(base,ep,site,cut,task,seed):
                    prompt=prompt_for(base,row['caption'],ep,site,cut,task)
                    prefix=i2id(len(base.part_ids))
                    values,meta=generate_geometry_programs(decoder,tok,geom.encode(base),prompt+prefix,decode,seed)
                    programs=[b for v in values for b in pair_boundaries(prefix+v['text'],2)]
                    return programs,dict(meta,prompt=prompt,generated_programs=programs)
                def pool(graph,row,ep,seed):
                    items=[];tokens=0
                    for cut in range(min(2,len(graph.part_ids)-len(protected.part_ids))+1):
                        base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
                        programs,meta=sample(base,ep,None,cut,'propose',seed)
                        tokens+=meta['generated_tokens']
                        for b in programs:
                            try:
                                candidate=realize_candidate(graph,b['text'],cut,len(protected.part_ids),RESOURCES,b['synthetic_END'])
                            except (ValueError,KeyError,TypeError,IndexError):
                                continue
                            items.append(candidate)
                    return items,dict(generated_tokens=tokens)
                def complete(base,row,ep,candidate,seed):
                    programs,meta=sample(base,ep,candidate.site,candidate.cut,'complete',seed)
                    return programs,dict(meta,cut=candidate.cut)
                loop=NextConstruction(ROOT,dict(config(pilot),maximum_decisions=1),TrialProxy(),sampler=None,checker=checker)
                loop.reset(checks=48,wall=120)
                trial=loop.construct_ranked(protected,current,row,[seed],pool,model,inputs,
                       [f['episode'],alt],complete,fixed_episode=forced)
                event=trial['events'][0]
                candidates={'provisional':event['ranked'],'completion':[]}
                for call in event['completions']:
                    # The runtime appends the original provisional candidate last as a fallback.
                    for value,program in call['rescored'][:-1]:
                        candidates['completion'].append(dict(program=program,cut=call['native']['cut'],score=value))
                measured={}
                commit=trial['commits'][0] if trial['commits'] else None
                chosen_key=(len(commit['removal_check_ids']),commit['program']) if commit else None
                oracle={}
                for stage,entries in candidates.items():
                    distinct={}
                    for e in sorted(entries,key=lambda e:-e['score']):
                        key=(e['cut'],e['program'])
                        if key in distinct:continue
                        if key not in oracle:
                            c=realize_candidate(current,e['program'],e['cut'],len(protected.part_ids),RESOURCES)
                            removals=[subgraph(current,range(len(current.part_ids)-d)) for d in range(1,c.cut+1)]
                            checks=[checker(g)['status'] for g in [*removals,*c.boundaries]]
                            later={'status':'UNREACHED'}
                            if all(v=='PASS' for v in checks):
                                later,_=check_followup(c.endpoint,f['followup'],checker)
                            oracle[key]=dict(checks=checks,followup=later['status'],reason=later.get('reason'),
                                             collision=later.get('collision',{}).get('status'))
                        distinct[key]=dict(**oracle[key],cut=e['cut'],program=e['program'],score=e['score'])
                    valid=[k for k,v in distinct.items() if v['followup']=='PASS']
                    measured[stage]=dict(distinct=len(distinct),successes=len(valid),available=bool(valid),
                                         top_success=bool(valid and next(iter(distinct)) in valid),
                                         installed_in_success_set=chosen_key in valid,entries=list(distinct.values()))
                end_status=oracle[chosen_key]['followup'] if chosen_key else 'UNINSTALLED'
                summary=dict(case=identifier,layout=f['layout'],seed=seed,condition=name,
                             selected_episode=event['episode'],followup=end_status,
                             stages={k:{a:b for a,b in v.items() if a!='entries'} for k,v in measured.items()})
                atomic_dump(path,dict(measurement=summary,candidate_oracle=measured,trial=trial))
                summaries.append(summary)
                print('Runtime',identifier,seed,name,end_status,flush=True)
    grouped={}
    for name in ('auto','related','control','none'):
        cases=[r for r in summaries if r['condition']==name]
        stages={}
        for stage in ('provisional','completion'):
            stats=[r['stages'][stage] for r in cases]
            stages[stage]=dict(trials=len(stats),nonempty=sum(x['distinct']>0 for x in stats),
                success_available=sum(x['available'] for x in stats),top_success=sum(x['top_success'] for x in stats),
                installed_success_from_available_set=sum(x['installed_in_success_set'] for x in stats))
        grouped[name]=dict(trials=len(cases),installed_followup_PASS=sum(r['followup']=='PASS' for r in cases),stages=stages)
    atomic_dump(run/'LIVE_POOL_METRICS.json',dict(by_condition=grouped,trials=summaries,
       denominator='per issued case and seed; conditional selection denominator is success_available; zero gives undefined',
       oracle_scope='post-decision oracle, outside policy budget; completion excludes provisional fallback'))
    return grouped

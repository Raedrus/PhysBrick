"""Registered fixed-candidate and live natural DEV comparisons."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from stage15_common import ROOT, read, sha
from train_policy_campaign import checked_protocol, source_code
from policy_campaign_runtime import load_full_runtime
from future_options_discover import atomic_dump
from pair_future_options import bind
from audit_operation_value import followup_status, target_present
from run_operation_value import candidate_oracle
from e2brick_plus.decisions import graph_from_payload


def arm_plan(spec):
    primary=spec['primary_fit_seed']
    yield from ((arm,primary) for arm in spec['arms'])
    for seed in spec['fit_seeds']:
        if seed!=primary:
            yield from ((arm,seed) for arm in spec['arms'][:4])


def installed_signature(raw):
    commits=raw['trial']['commits']
    return None if not commits else (len(commits[0]['removal_check_ids']), commits[0]['program'])


def evidence(raw,oracle,goal):
    trial=raw['trial']
    events=trial['events']
    event=events[0] if events else {}
    proposals=[(p['cut'],p['program']) for p in event.get('ranked',[])]
    keys=list(dict.fromkeys(proposals))
    endpoint=None
    if trial['commits']:
        commit=trial['commits'][0]
        final=graph_from_payload(commit['endpoint'])
        parent=graph_from_payload(commit['generation_parent'])
        interfaces=dict(Counter(str(e['family']) for e in final.edges[len(parent.edges):]))
        if raw['goal']=='PASS':
            payload=raw['followup']['endpoint'] or commit['endpoint']
            assert target_present(payload,goal)
        endpoint=dict(cut=len(commit['removal_check_ids']),site=commit['site'],
                      program=commit['program'],interfaces=interfaces)
    usable=[p for p in keys if oracle[p]['first_edit_pass']]
    observed_goals={followup_status(oracle[p]['followup']) for p in usable}
    return {k:raw[k] for k in ('operation','episode','goal','label','checker_requests','solver_attempts',
                               'generated_tokens','removal_checks','rank')} | dict(
               installed=endpoint, eligible_proposals=len(keys), verified_first_edit_proposals=len(usable),
               possible_later_pass='PASS' in observed_goals,
               cold_generation_seconds=sum(r['seconds'] for r in raw['generation_calls']),
               generation_requests=len(raw['generation_calls']),
               prompt_tokens=sum(v.get('prompt_tokens',0)*v['samples_requested'] for v in raw['generation_calls']),
               timing_wall=trial['elapsed_seconds'])


def oracle_receipts(runtime,row,data):
    pairs=[]
    for value in data:
        for event in value['trial']['events']:
            pairs.extend((x['cut'],x['program']) for x in event['ranked'])
            pairs.extend((c['native']['cut'],p) for c in event['completions'] for _,p in c['rescored'])
    protected,start=map(graph_from_payload,(row['parent'],row['fork']))
    return candidate_oracle(start,protected,row['target'],pairs,runtime.checker)


def panel(run,runtime,row,seed,spec):
    bank=runtime.bank()
    paths={}
    primary_slot = row['retrieval'][0]['group'] if row['retrieval'] else None
    old_control = next((v['id'] for v in reversed(row['retrieval']) if v['group']!=primary_slot),None)
    v3_ids=list(dict.fromkeys([*row['eligible_history_ids'],*([old_control] if old_control else [])]))
    for mode in ('fixed','live'):
        arms={}
        for arm,fit in arm_plan(spec):
            tag=f'{arm}:{fit}'
            histories=[runtime.memory[k] for k in v3_ids] if arm=='frozen_v3' else None
            result=runtime.run_fork(row,seed,arm=arm,fit_seed=fit,bank=bank,fixed_pool=mode=='fixed',
                                    episodes=histories)
            assert result['checker_requests']<=spec['checks']
            assert result['generated_tokens']<=spec['total_tokens']
            assert len(result['generation_calls'])<=spec['max_calls']
            arms[tag]=result
        if mode=='fixed':
            def proposed(result):
                event=result['trial']['events'][0] if result['trial']['events'] else {}
                return {(p['cut'],p['program']) for p in event.get('ranked',[])}
            pools=list(map(proposed,arms.values()))
            assert all(values==pools[0] for values in pools)
        oracle=oracle_receipts(runtime,row,arms.values())
        states={followup_status(v['followup']) for v in oracle.values() if v['first_edit_pass']}
        diagnostic='PASS' in states and any(status.endswith('_FAIL') for status in states)
        metrics={name:evidence(value,oracle,row['target']) for name,value in arms.items()}
        file=run/'dev'/f"{row['case']['source_id']}_{seed}_{mode}.json"
        atomic_dump(file,dict(source=row['case']['source_id'],family=row['case']['group_id'],seed=seed,mode=mode,
             target=row['target'],metrics=metrics,arms=arms,oracle=list(oracle.values()),diagnostic=diagnostic,
             oracle_requests=sum(len(v['checks'])+(v['followup'].get('endpoint') is not None) for v in oracle.values())))
        paths[mode]=file.name
    return paths


def bootstrap(values):
    if not values:
        return None
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261118)
    draw=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return dict(mean=float(x.mean()), percentile_95=[float(v) for v in np.quantile(draw,[.025,.975])],
                families=len(x), resamples=10000)


def paired(data, arm, comparator):
    families=defaultdict(list)
    decisions=Counter()
    for r in data:
        a,b=r['metrics'][arm],r['metrics'][comparator]
        fa,fb=int(a['goal']=='PASS'),int(b['goal']=='PASS')
        families[r['family']].append((fa,fb,a['label'],b['label']))
        decisions['episode_changed']+=a['episode']!=b['episode']
        decisions['operation_changed']+=a['operation']!=b['operation']
        decisions['installed_program_or_site_changed']+=a['installed']!=b['installed']
        if a['label'] is None or b['label'] is None:
            decisions['unresolved_pair']+=1
        else:
            decisions['observed_net_positive']+=int(a['label']>b['label'])
            decisions['observed_net_negative']+=int(a['label']<b['label'])
        if a['operation']=='restore' and b['operation'] in {'continue','alternative'}:
            if a['label'] is None or b['label'] is None:
                bucket='rollback_indeterminate'
            elif a['label']>b['label']:
                bucket='rollback_useful'
            elif a['label']<b['label']:
                bucket='rollback_harmful'
            elif a['label']==1:
                bucket='rollback_unnecessary_for_target'
            else:
                bucket='rollback_both_failed'
            decisions[bucket]+=1
    values=[mean(a-b for a,b,_,_ in records) for records in families.values()]
    complete=[mean(x-y for _,_,x,y in records if x is not None and y is not None)
              for records in families.values()
              if any(x is not None and y is not None for _,_,x,y in records)]
    return dict(all_registered_binary_success=bootstrap(values),observed_pairs_only=bootstrap(complete),
        paired_decisions=dict(decisions),registered_starts=len(data),
        per_family={k:dict(starts=len(lst),full_PASS=sum(a for a,_,_,_ in lst),
                           control_PASS=sum(b for _,b,_,_ in lst),
                           observed_pairs=sum(x is not None and y is not None for _,_,x,y in lst))
                    for k,lst in families.items()})


def aggregate(data,spec):
    tags=[f'{name}:{seed}' for name,seed in arm_plan(spec)]
    stats={}
    for name in tags:
        detail=[r['metrics'][name] for r in data]
        observed_interfaces=Counter()
        for m in detail:
            if m['installed']:
                observed_interfaces.update(m['installed']['interfaces'])
        stats[name]=dict(starts=len(detail),goals=dict(Counter(r['goal'] for r in detail)),
            operations=dict(Counter(r['operation'] for r in detail)),
            consulted=sum(bool(r['episode']) for r in detail),
            installs=sum(bool(r['installed']) for r in detail),
            viable_goal_proposal=sum(r['possible_later_pass'] for r in detail),
            observed_interfaces=dict(observed_interfaces),
            **{k:sum(r[k] for r in detail) for k in ('checker_requests','solver_attempts','generated_tokens',
                          'removal_checks','cold_generation_seconds','generation_requests','prompt_tokens')})
    primary=spec['primary_fit_seed']
    comparisons={f'full:{primary}_vs_{name}':paired(data,f'full:{primary}',name)
                 for name in tags if name!=f'full:{primary}'}
    for seed in spec['fit_seeds']:
        for left,right in [('episode_off','both_off'),('early_off','both_off')]:
            a,b=f'{left}:{seed}',f'{right}:{seed}'
            comparisons[f'{a}_vs_{b}']=paired(data,a,b)
        if seed!=primary:
            for right in ('episode_off','early_off','both_off'):
                a,b=f'full:{seed}',f'{right}:{seed}'
                comparisons[f'{a}_vs_{b}']=paired(data,a,b)
    families={r['family'] for r in data}
    family_rows={family:[r for r in data if r['family']==family] for family in sorted(families)}
    factorial={}
    for seed in spec['fit_seeds']:
        values=[]
        for family, rows in family_rows.items():
            def success(name):
                return mean(r['metrics'][f'{name}:{seed}']['goal']=='PASS' for r in rows)
            y11,y01,y10,y00=map(success,('full','episode_off','early_off','both_off'))
            values.append([y11-y01,y11-y10,(y11-y01)-(y10-y00)])
        factorial[seed]={k:bootstrap([v[i] for v in values]) for i,k in enumerate(
            ('episode_effect_with_early','early_effect_with_episode','interaction'))}
    return dict(arms=stats,comparisons=comparisons, factor_effects=factorial,
                starts=len(data),family_count=len(families),oracle_requests=sum(r['oracle_requests'] for r in data))


def main(run):
    spec=checked_protocol(run)
    train_reg=read(run/'TRAIN_REGISTRATION.json')
    assert all(sha(Path(p))==h for p,h in train_reg['bindings'].items())
    bind(run,'DEV',[run/'COHORT_REGISTRATION.json',run/'TRAIN_REGISTRATION.json',run/'FIT.json',
                     run/'attachment_policy.pt',Path(__file__),*source_code()],
         dict(arms=[list(v) for v in arm_plan(spec)],gen_seeds=spec['seeds'],
              evaluation_modes=['fixed','live']))
    cohort=read(run/'COHORT.json')['cohort']
    train_group={r['case']['group_id'] for r in cohort['TRAIN']}
    assert not train_group & {r['case']['group_id'] for r in cohort['DEV']}
    assert all(r['case']['split']=='DEV' for r in cohort['DEV'])
    torch.set_num_threads(2)
    runtime=load_full_runtime(run)
    directory=run/'dev'
    directory.mkdir(exist_ok=True)
    for r in cohort['DEV']:
        for seed in spec['seeds']:
            sid=r['case']['source_id']
            if all((directory/f'{sid}_{seed}_{mode}.json').exists() for mode in ('fixed','live')):
                continue
            paths=panel(run,runtime,r,seed,spec)
            fixed=read(directory/paths['fixed'])
            live=read(directory/paths['live'])
            tag=f"full:{spec['primary_fit_seed']}"
            print('DEV',sid,seed, fixed['metrics'][tag]['goal'],live['metrics'][tag]['goal'],flush=True)
    panels = [read(p) for p in sorted(directory.glob('*.json'))]
    assert len(panels)==2*len(cohort['DEV'])*len(spec['seeds'])
    stats={}
    for mode in ('fixed','live'):
        selected=[p for p in panels if p['mode']==mode]
        stats[mode]=dict(all=aggregate(selected,spec),
                         diagnostic=aggregate([p for p in selected if p['diagnostic']],spec))
    atomic_dump(run/'CAMPAIGN_RESULTS.json',dict(modes=stats, protocols=dict(censoring='UNKNOWN, UNQUALIFIED and BUDGET retained',
                         paired_observed_only='masked labels excluded per pair', primary='all registered starts')))
    print('DEV_COMPLETE',len(panels),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

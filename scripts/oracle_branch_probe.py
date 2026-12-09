"""Develop and measure using full offline certificates, with no policy import."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from collect_delayed_sequence import PHYSICAL, edit_candidate, inspect_state, verify
from delayed_sequence_geometry import materialize
from e2brick_plus.decisions import graph_from_payload, graph_payload
from future_options_discover import atomic_dump
from pair_future_options import bind
from register_operation_value import load_profile, receipt
from run_operation_value import REALIZATION_ERRORS
from stage15_common import ROOT,read
from stage16_v4_contract import retained
from train_edit_ranker import registered

STEPS=('EDIT','TARGET_1','TARGET_2')


def exact(state,requested,checker,observed):
    graph=state.endpoint
    assert np.allclose(graph.transforms[-1],requested['pose'],atol=.0001,rtol=0)
    assert graph.part_ids[-1]==requested['definition']['part']
    assert graph.colors[-1]==requested['definition']['color']
    retained(observed,graph_payload(graph))
    return dict(inspect_state(graph,checker),program=state.program,site=state.site)


def targets(graph,goals,protected,check,observed):
    base_index=len(graph.part_ids)
    cells=[]
    for target in goals:
        try:
            state=materialize(graph,target,protected,base_index)
        except REALIZATION_ERRORS as error:
            cells.append(dict(status='UNREALIZED',error=str(error)))
            return cells
        cell=exact(state,target,check,observed)
        cells.append(cell)
        if cell['status']!='PASS':
            return cells
        graph=state.endpoint
    return cells


def oracle(row,plan,check):
    original=row['fork']
    protected=len(row['parent']['part_ids'])
    retained(row['parent'],original)
    graph=graph_from_payload(original)
    qualified=inspect_state(graph,check)
    assert qualified['status']=='PASS'
    if not plan['goals']:
        return dict(baseline=[],branches=[],qualified=qualified,winners=[],physical_failures=[],
                    late_failures=[],late_intrusion=[],late_dependency=False)
    goals=plan['goals']
    baseline=targets(graph,goals,protected,check,original)
    branches=[]
    winners=[]
    physical=[]
    late=[]
    intrusion=[]
    for index,option in enumerate(plan['branches']):
        reports=[]
        try:
            state=edit_candidate(graph,option,protected)
        except REALIZATION_ERRORS as error:
            reports.append(dict(status='UNREALIZED',error=str(error)))
        else:
            reports.append(exact(state,option,check,original))
            if reports[0]['status']=='PASS':
                reports.extend(targets(state.endpoint,goals,protected,check,original))
        status=reports[-1]['status']
        if len(reports)==3 and status=='PASS':
            winners.append(index)
        if status in PHYSICAL:
            physical.append(index)
            if len(reports)==3:
                late.append(index)
                edit=len(original['part_ids'])
                if status=='COLLISION_FAIL' and (edit,edit+2) in reports[-1]['colliding_pairs']:
                    intrusion.append(index)
        branches.append(dict(index=index,receipts=reports,status=status,failed_at=(
            None if status=='PASS' else STEPS[len(reports)-1])))
    return dict(baseline=baseline,branches=branches,qualified=qualified,winners=winners,
                physical_failures=physical,late_failures=late,late_intrusion=intrusion,
                late_dependency=(goals[1]['address']['kind']=='previous_target'))


def per_source(run,row,role,profile):
    sid=row['case']['source_id']
    out=run/'oracle'/role/f'{sid}.json'
    if not out.exists():
        plan=read(run/'plans'/out.name)
        report=oracle(row,plan,lambda g:receipt(g,profile))
        atomic_dump(out,dict(report,source=sid,family=row['case']['group_id'],eligible=plan['eligible']))
    report=read(out)
    wins=len(report['winners'])
    branches=report['branches']
    late=bool(wins and report['late_failures'])
    return role,dict(sources=1,eligible=int(report['eligible']),branches=len(branches),wins=wins,
        any_winner=int(bool(wins)),no_winner=int(not wins),multiple_winners=int(wins>1),
        single_winner=int(wins==1),all_winners=int(bool(wins) and wins==len(branches)),
        discriminating=int(bool(wins and report['physical_failures'])),
        downstream_divergence=int(late),downstream_dependent=int(late and report['late_dependency']),
        baseline_complete=int([x['status'] for x in report['baseline']]==['PASS','PASS']),
        unknown_branches=sum(x['status']=='UNKNOWN' for x in branches),
        primitive_requests=1+sum('receipt' in t for b in branches for t in b['receipts'])+
                           sum('receipt' in t for t in report['baseline']))


def main(run,stage):
    spec=registered(run)
    verify(run/'PLANS_REGISTRATION.json')
    roles={'TRAIN':('donor_train','fit_train'),'DEV':('fresh_dev',),'CHALLENGE':('challenge_dev',)}[stage]
    extra=[]
    if stage!='TRAIN':
        extra=[run/'EVALUATION_REGISTRATION.json']
        verify(extra[0])
        if stage=='CHALLENGE':
            assert read(run/'TRAIN_DIAGNOSTIC.json')['constructed_activated']
    else:
        assert not (run/'DEV_ORACLE_REGISTRATION.json').exists()
    bind(run,stage+'_ORACLE',[Path(__file__),run/'PLANS_REGISTRATION.json',
         ROOT/'scripts/collect_delayed_sequence.py',ROOT/'src/e2brick_plus/future_mechanics.py',*extra],
         dict(roles=roles,protected_opened=False,uses_model_ranking=False))
    profile=load_profile()
    rows=read(run/'COHORT.json')['cohort']
    counters={role:Counter() for role in roles}
    for role in roles:
        (run/'oracle'/role).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=spec['workers'],mp_context=get_context('fork')) as pool:
        jobs=[pool.submit(per_source,run,row,role,profile) for role in roles for row in rows[role]]
        for i,job in enumerate(as_completed(jobs),1):
            role,counts=job.result()
            counters[role].update(counts)
            if i%15==0 or i==len(jobs):
                print(stage,i,len(jobs),role,dict(counters[role]),flush=True)
    atomic_dump(run/f'{stage}_YIELD.json',{role:dict(c) for role,c in counters.items()})


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])

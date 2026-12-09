"""Record both exact native branches with separate baseline and dependency evidence."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from bricknet.collision import colliding_pairs

from audit_operation_value import followup_status
from crossover_geometry import native_pose
from delayed_sequence_geometry import materialize
from e2brick_plus.decisions import graph_from_payload, graph_payload
from executable_transfer_geometry import compile_candidate
from future_options_discover import atomic_dump
from pair_future_options import bind
from register_operation_value import load_profile, receipt
from run_operation_value import REALIZATION_ERRORS
from stage15_common import ROOT, read, sha
from stage16_v4_contract import retained
from train_edit_ranker import registered

PHYSICAL=('COLLISION_FAIL','STATIC_FAIL')


def edit_candidate(graph,edit,protected):
    site=tuple(edit['site'])
    data,_=native_pose(graph,site,edit['definition'])
    return compile_candidate(graph,protected,site,0,data)


def inspect_state(graph,checker):
    rec=checker(graph)
    status=followup_status(dict(status=rec['status'],receipt=rec))
    collisions=colliding_pairs(graph.part_ids,graph.transforms) if status=='COLLISION_FAIL' else []
    return dict(status=status,receipt=rec,endpoint=graph_payload(graph),colliding_pairs=collisions)


def evaluate_candidate(candidate,base,specification,checker,tolerance):
    graph=candidate.endpoint
    assert np.allclose(graph.transforms[-1],specification['pose'],atol=tolerance,rtol=0)
    assert graph.part_ids[-1]==specification['definition']['part']
    assert graph.colors[-1]==specification['definition']['color']
    retained(base,graph_payload(graph))
    return dict(inspect_state(graph,checker),program=candidate.program,site=candidate.site)


def continuation(graph,sequence,fixed,protected,tolerance,checker):
    checks=[]
    first_index=len(graph.part_ids)
    for goal in sequence:
        try:
            item=materialize(graph,goal,protected,first_index)
        except REALIZATION_ERRORS as error:
            checks.append(dict(status='UNREALIZED',error=str(error)))
            break
        checks.append(evaluate_candidate(item,fixed,goal,checker,tolerance))
        if checks[-1]['status']!='PASS':
            break
        graph=item.endpoint
    return checks


def statuses(checks):
    return [c['status'] for c in checks]


def dependent(plan,graph,branches,fixed,protected,tolerance,checker):
    if plan['declared_dependency']:
        return 'DIRECT_TARGET_DEPENDENCY',None
    # The counterfactual omits target one and checks the same absolute target
    # two with its unchanged observed-prefix parent and original edit.
    skipped=[continuation(branch,[plan['sequence'][1]],fixed,protected,tolerance,checker)
             for branch in graph]
    previous=[b[-1]['status'] for b in branches]
    bypass=[b[-1]['status'] for b in skipped]
    if bypass==previous:
        return 'INDEPENDENT_DELAYED_PADDING',skipped
    if all(s in (*PHYSICAL,'PASS') for s in bypass):
        return 'INTERVENING_MATTERS',skipped
    return 'DEPENDENCY_UNRESOLVED',skipped


def certify(graph,protect,plan,spec,checker):
    fixed=graph_payload(graph)
    retained(protect,fixed)
    n=len(graph.part_ids)
    p=len(protect['part_ids'])
    sequence=plan['sequence']
    tol=spec['sequence']['paired_pose_atol']
    a,b=plan['edits']
    assert a['definition']==b['definition'] and a['site']!=b['site']
    assert not np.allclose(a['pose'],b['pose'],atol=tol,rtol=0)
    out={name:plan[name] for name in ('id','method','scope','declared_dependency')}
    untouched=continuation(graph,sequence,fixed,p,tol,checker)
    out['target_on_untouched']=untouched
    if statuses(untouched)!=['PASS','PASS']:
        return dict(out,status='BASELINE_NOT_PASS')
    edited=[]
    out['first_moves']=[]
    for edit in (a,b):
        try:
            item=edit_candidate(graph,edit,p)
        except REALIZATION_ERRORS as error:
            out['first_moves'].append(dict(status='UNREALIZED',error=str(error)))
            continue
        out['first_moves'].append(evaluate_candidate(item,fixed,edit,checker,tol))
        edited.append(item.endpoint)
    if statuses(out['first_moves'])!=['PASS','PASS']:
        return dict(out,status='FIRST_MOVES_NOT_BOTH_PASS')
    branches=[continuation(edit,sequence,fixed,p,tol,checker) for edit in edited]
    out['branches']=branches
    out['admissible']=True
    out['common_next']=all(b[0]['status']=='PASS' for b in branches)
    if not out['common_next']:
        return dict(out,status='NO_COMMON_CHECKED_NEXT')
    assert branches[0][0]['site']==branches[1][0]['site']
    assert np.allclose(branches[0][0]['endpoint']['transforms'][-1],
                       branches[1][0]['endpoint']['transforms'][-1],atol=tol,rtol=0)
    last=[b[1]['status'] for b in branches]
    out['last']=last
    if last.count('PASS')!=1 or next(s for s in last if s!='PASS') not in PHYSICAL:
        return dict(out,status='NO_VERIFIED_LATE_DIVERGENCE')
    good=last.index('PASS')
    bad=1-good
    missed=branches[bad][1]
    if missed['status']=='COLLISION_FAIL' and (n,n+2) not in missed['colliding_pairs']:
        return dict(out,status='LATE_COLLISION_NOT_ATTRIBUTED')
    mechanism,skip=dependent(plan,edited,branches,fixed,p,tol,checker)
    return dict(out,status='DELAYED',good=good,bad=bad,dependency=mechanism,
                divergence_at=2,counterfactual_skip_target_one=skip)


def per_source(run,row,role,spec,profile):
    source=row['case']['source_id']
    path=run/'labels'/role/f'{source}.json'
    if path.exists():
        return role,read(path)['counts']
    plans=read(run/'plans'/f'{source}.json')['plans']
    graph=graph_from_payload(row['fork'])
    check=lambda g:receipt(g,profile)
    results=[certify(graph,row['parent'],plan,spec,check) for plan in plans]
    counts=Counter(result['status'] for result in results)
    counts.update(result['scope']+'_'+result['status'] for result in results)
    counts.update(result['method']+'_'+result['status'] for result in results)
    counts.update(result['dependency'] for result in results if result['status']=='DELAYED')
    counts.update(sources=1,plans=len(results),with_plan=bool(results),
                  with_common_next=any(x.get('common_next') for x in results),
                  with_delayed=any(x['status']=='DELAYED' for x in results),
                  with_release_delay=any(x['status']=='DELAYED' and x['scope']=='release' for x in results),
                  with_true_dependent_delay=any(x.get('dependency') in ('DIRECT_TARGET_DEPENDENCY',
                      'INTERVENING_MATTERS') for x in results),
                  with_constructed_dependent_delay=any(x['scope']=='constructed' and
                      x.get('dependency')=='DIRECT_TARGET_DEPENDENCY' for x in results))
    atomic_dump(path,dict(source=source,family=row['case']['group_id'],role=role,
                         observed=row['fork'],protected=row['parent'],results=results,counts=dict(counts)))
    return role,dict(counts)


def verify(path):
    assert all(sha(Path(p))==h for p,h in read(path)['bindings'].items()),path


def main(run,stage):
    spec=registered(run)
    verify(run/'PLANS_REGISTRATION.json')
    extra=[]
    if stage=='TRAIN':
        roles=('donor_train','fit_train')
    else:
        roles={'PRIMARY':('fresh_dev',),'CHALLENGE':('challenge_dev',)}[stage]
        extra=[run/'EVALUATION_REGISTRATION.json',run/'FIT.json',run/'MODELS.pt']
        verify(extra[0])
        if stage=='CHALLENGE':
            assert read(run/'CONTINGENCY.json')['activated']
            extra.extend(run/p for p in ('CONTINGENCY.json','PRIMARY_YIELD.json','TRAIN_YIELD.json'))
    bind(run,stage+'_OUTCOMES',[Path(__file__),run/'PLANS_REGISTRATION.json',
        ROOT/'scripts/register_operation_value.py',ROOT/'src/e2brick_plus/future_mechanics.py',*extra],
        dict(roles=roles,protected_opened=False))
    profile=load_profile()
    cohort=read(run/'COHORT.json')['cohort']
    counts={role:Counter() for role in roles}
    for role in roles:
        (run/'labels'/role).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=spec['workers'],mp_context=get_context('fork')) as pool:
        jobs=[pool.submit(per_source,run,row,role,spec,profile) for role in roles for row in cohort[role]]
        for j,job in enumerate(as_completed(jobs),1):
            role,items=job.result()
            counts[role].update(items)
            if j%5==0 or j==len(jobs):
                print(stage,j,'/',len(jobs),role,dict(counts[role]),flush=True)
    atomic_dump(run/(stage+'_YIELD.json'),{r:dict(values) for r,values in counts.items()})


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])

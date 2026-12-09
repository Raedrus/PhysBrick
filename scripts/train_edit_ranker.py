"""Collect native TRAIN contrasts and train a family-balanced edit residual."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F
from stage15_common import ROOT, read, sha
from register_edit_ranker import V4
from policy_campaign_runtime import load_full_runtime
from edit_ranker_runtime import VisibleInputs, checked_arm, residual_vector
from audit_operation_value import followup_status, target_present
from run_operation_value import downstream
from evaluate_policy_campaign import oracle_receipts
from future_options_discover import atomic_dump
from pair_future_options import bind
from next_model_refinement_cases import RESOURCES
from e2brick_plus.attachment_policy import signed_spatial_match
from e2brick_plus.connector_ranker import CandidateResidual, ground_request
from e2brick_plus.decisions import graph_from_payload, graph_payload, subgraph
from e2brick_plus.next_model import realize_candidate


def registered(run):
    record=read(run/'COHORT_REGISTRATION.json')
    for path,digest in record['bindings'].items():
        if sha(Path(path))!=digest:
            raise ValueError(f'cohort input changed: {path}')
    return record['protocol']


def sources():
    return [Path(__file__), ROOT/'scripts/edit_ranker_runtime.py',
            ROOT/'scripts/policy_campaign_runtime.py', ROOT/'src/e2brick_plus/connector_ranker.py',
            ROOT/'scripts/evaluate_policy_campaign.py', ROOT/'scripts/run_operation_value.py',
            ROOT/'src/e2brick_plus/next_model.py']


def offered(value, *, only_provisional=False):
    event=next(iter(value['trial']['events']),{})
    keys=[(v['cut'],v['program']) for v in event.get('ranked',[])]
    if not only_provisional:
        keys += [(call['native']['cut'],p) for call in event.get('completions',[]) for _,p in call['rescored']]
    return list(dict.fromkeys(keys))


def undo_difference(before, after):
    identities={k:dict(before=before[k],after=after[k]) for k in ('part_ids','colors','transforms')
                if before[k]!=after[k]}
    left={json.dumps(e,sort_keys=True) for e in before['edges']}
    right={json.dumps(e,sort_keys=True) for e in after['edges']}
    a=sorted(sorted(g) for g in before['components'])
    b=sorted(sorted(g) for g in after['components'])
    return dict(stored_identities_or_poses=identities,
                missing_retained_edges=[json.loads(e) for e in sorted(left-right)],
                extra_retained_edges=[json.loads(e) for e in sorted(right-left)],
                changed_components=None if a==b else dict(before=a,after=b))


def obstruction(runtime,row,seed_arms,*,allow_history=False):
    count=len(row['fork']['part_ids'])
    blocked=[]
    for seed,values in seed_arms:
        baseline=[v for v in values if allow_history or v['episode'] is None]
        oracle=oracle_receipts(runtime,row,baseline)
        candidates={k for value in baseline for k in offered(value,only_provisional=True)}
        for k in candidates:
            r=oracle[k]
            if (k[0]==0 and len(r['endpoint']['part_ids'])==count+1 and r['first_edit_pass'] and
                    followup_status(r['followup'])=='COLLISION_FAIL'):
                blocked.append((sha256(k[1].encode()).hexdigest(),seed,k,r))
    if not blocked:
        return dict(status='NO_NATURAL_CHECKED_ONE_PART_OBSTRUCTION')
    rejected=[]
    for _,seed,k,witness in sorted(blocked,key=lambda v:v[:2]):
        edited=graph_from_payload(witness['endpoint'])
        undo=subgraph(edited,range(count))
        restored=graph_payload(undo)
        delta=undo_difference(row['fork'],restored)
        if any(delta.values()):
            rejected.append(dict(status='UNDO_TOPOLOGY_OR_IDENTITY_CHANGED',seed=seed,program=k[1],difference=delta))
            continue
        allowed=runtime.checker(undo)
        later=downstream(undo,row['target'],runtime.checker)
        if allowed['status']!='PASS' or followup_status(later)!='PASS':
            rejected.append(dict(status='ORIGINAL_UNDO_NOT_DECISIVE',seed=seed,program=k[1],
                                 undo=allowed,after_undo=later))
            continue
        assert target_present(later['endpoint'] or restored,row['target'])
        return dict(status='QUALIFIED',seed=seed,blocker_program=k[1],fork=witness['endpoint'],
                    blocker=witness,undo=allowed,after_undo=later,undo_rejected=rejected,
                    undo_graph=restored,baseline_graph=row['fork'])
    return dict(status='NO_EXACT_CHECKED_UNDO',undo_rejected=rejected)


def collect(run,runtime,rows,spec):
    directory=run/'train_candidates'
    directory.mkdir(exist_ok=True)
    all_groups=[]
    for row in rows:
        sid=row['case']['source_id']
        path=directory/f'{sid}.json'
        if path.exists():
            all_groups += read(path)['groups']
            continue
        raw=[(seed,read(V4/'train'/f'{sid}_{seed}.json')['arms']) for seed in spec['generation_seeds']]
        obstructed=obstruction(runtime,row,raw)
        if obstructed['status']!='QUALIFIED':
            no_history=obstructed
            obstructed=obstruction(runtime,row,raw,allow_history=True)
            obstructed['discovery']='TRAIN_all_archived_native_histories'
            obstructed['no_history_screen']=no_history
        else:
            obstructed['discovery']='TRAIN_no_history_provisional'
        expanded=[('ordinary',row,seed,values) for seed,values in raw]
        if obstructed['status']=='QUALIFIED':
            fork=dict(row,fork=obstructed['fork'])
            for seed in spec['generation_seeds']:
                value=checked_arm(runtime,fork,seed,'original',None,runtime.bank())
                expanded.append(('obstructed',fork,seed,[value]))
        groups=[]
        for mode,fork,seed,values in expanded:
            oracle=oracle_receipts(runtime,fork,values)
            by_episode=defaultdict(set)
            for v in values:
                by_episode[v['episode']].update(offered(v))
            initial=next((v['trial']['initial_check']['receipt'] for v in values
                          if v['trial']['initial_check'] and v['trial']['initial_check']['status']=='PASS'),None)
            for episode,keys in sorted(by_episode.items(),key=lambda v:str(v[0])):
                candidates=[]
                for key in sorted(keys):
                    o=oracle[key]
                    status=followup_status(o['followup'])
                    first=o['first_edit_pass']
                    target=(1 if status=='PASS' else 0 if status.endswith('_FAIL') else None) if first else None
                    candidates.append(dict(o,later_status=status,label=target))
                groups.append(dict(source=sid,family=row['case']['group_id'],kind=mode,seed=seed,episode=episode,
                    fork=fork['fork'],parent=fork['parent'],caption=fork['caption'],
                    mechanics=initial,candidates=candidates,source_run=str(V4)))
        atomic_dump(path,dict(case=row['case'],obstruction=obstructed,groups=groups,
                              obstruction_trial_receipts=[v for mode,_,_,values in expanded if mode=='obstructed' for v in values]))
        all_groups+=groups
        print('TRAIN_CANDIDATES',sid,obstructed['status'],len(groups),sum(len(g['candidates']) for g in groups),flush=True)
    return all_groups


def fit(run,runtime,groups,spec):
    pairs=defaultdict(list)
    vectors,baseline,manifest=[],[],[]
    wrapped=VisibleInputs(runtime.inputs)
    with torch.inference_mode():
        for g in groups:
            row={k:g[k] for k in ('source','family','kind','seed','episode')}
            graph=graph_from_payload(g['fork'])
            grounding=ground_request(graph,g['caption'])
            counts=Counter('first_edit_not_pass' if not v['first_edit_pass'] else
                           'later_pass' if v['label']==1 else 'later_fail' if v['label']==0 else 'later_masked'
                           for v in g['candidates'])
            if grounding.site is None or g['mechanics'] is None or not (counts['later_pass'] and counts['later_fail']):
                manifest.append(dict(row,counts=dict(counts),grounding=grounding.status,encoded=[]))
                continue
            positions={0:[],1:[]}
            episode=runtime.memory.get(g['episode'])
            cache={}
            encoded=[]
            for item in g['candidates']:
                label=item['label']
                if label is None:
                    continue
                c=realize_candidate(graph,item['program'],item['cut'],len(g['parent']['part_ids']),RESOURCES)
                features=wrapped.prepare(graph,g['caption'],episode,c,g['mechanics'])
                vector=residual_vector(runtime.frozen,features,cache)
                raw=float(runtime.frozen(features,cache=cache)[0])
                score=raw+runtime.direction_weight*signed_spatial_match(graph,c,g['caption'])
                pos=len(vectors)
                positions[label].append(pos)
                vectors.append(vector.cpu())
                baseline.append(score)
                encoded.append(dict(index=pos,cut=item['cut'],program=item['program'],label=label))
            manifest.append(dict(row,counts=dict(counts),grounding=grounding.status,encoded=encoded))
            pairs[g['family']].append(positions)
    torch.manual_seed(spec['fit_seed'])
    model=CandidateResidual(runtime.width)
    if not pairs:
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        fitted=False
        consumed=[]
        final_loss=None
    else:
        x=torch.stack(vectors)
        base=torch.tensor(baseline)
        rng=random.Random(spec['fit_seed'])
        families=sorted(pairs)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.05)
        consumed=[]
        for i in range(spec['fit_updates']):
            slots=rng.sample(families,k=min(len(families),spec['families_per_update']))
            pair_indices=[]
            for family in slots:
                group=rng.choice(pairs[family])
                pair_indices.append((rng.choice(group[1]),rng.choice(group[0])))
            consumed.append(pair_indices)
            a,b=torch.tensor(pair_indices,dtype=torch.long).T
            a_score=model(x[a])
            b_score=model(x[b])
            loss=F.softplus(-(base[a]-base[b]+a_score-b_score)).mean()+.01*(a_score.square()+b_score.square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        final_loss=float(loss.detach())
        fitted=True
    checkpoint=run/'ranker.pt'
    torch.save(dict(width=runtime.width,v4_sha256=sha(V4/'attachment_policy.pt'),head=model.state_dict()),checkpoint)
    restored=CandidateResidual(runtime.width).eval()
    restored.load_state_dict(torch.load(checkpoint,weights_only=True)['head'],strict=True)
    probe=torch.stack(vectors[:32]) if vectors else torch.zeros(1,runtime.width+18)
    with torch.inference_mode():
        torch.testing.assert_close(model(probe),restored(probe),atol=0,rtol=0)
        torch.testing.assert_close(model.to(runtime.device)(probe.to(runtime.device)),
                                   restored.to(runtime.device)(probe.to(runtime.device)),atol=0,rtol=0)
    atomic_dump(run/'SUPERVISION.json',dict(groups=manifest,consumed_pair_indices=consumed))
    atomic_dump(run/'FIT.json',dict(checkpoint_sha256=sha(checkpoint),fitted=fitted,
        training_families_with_opposition=len(pairs),groups_with_opposition=sum(map(len,pairs.values())),
        exact_reload_cpu_gpu=True,candidate_rows=len(vectors),pair_visits=sum(map(len,consumed)),
        updates=len(consumed),final_loss=final_loss))
    print('FIT',read(run/'FIT.json'),flush=True)


def main(run):
    spec=registered(run)
    rows=read(V4/'COHORT.json')['cohort']['TRAIN']
    assert all(r['case']['split']=='TRAIN' for r in rows)
    dev=read(run/'COHORT.json')['DEV']
    groundings=[]
    for r in rows+dev:
        grounding=ground_request(graph_from_payload(r['fork']),r['caption'])
        assert grounding.status=='GROUNDED' and tuple(r['target']['site'])==grounding.site
        groundings.append(dict(source=r['case']['source_id'],split=r['case']['split'],
                               status=grounding.status,site=grounding.site))
    atomic_dump(run/'RESERVATION_GROUNDING.json',groundings)
    bind(run,'TRAIN',[run/'COHORT_REGISTRATION.json',run/'RESERVATION_GROUNDING.json',
                      ROOT/'experiments/next_model_v5/reservation_intent.json',ROOT/'experiments/next_model_v5/exact_undo.json',*sources()],
        dict(scope='TRAIN native offered candidate receipts and conditional obstruction collections',seed=spec['fit_seed']))
    torch.set_num_threads(2)
    runtime=load_full_runtime(V4)
    fit(run,runtime,collect(run,runtime,rows,spec),spec)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

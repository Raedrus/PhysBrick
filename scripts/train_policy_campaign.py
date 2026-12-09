"""Collect policy-matched TRAIN receipts and fit two attachment policy seeds."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from stage15_common import ROOT, read, sha
from register_policy_campaign import REFINEMENT
from future_options_discover import atomic_dump
from pair_future_options import bind
from policy_campaign_direction import run_direction
from policy_campaign_runtime import Runtime
from e2brick_plus.attachment_policy import ACTIONS, AttachmentValue, available_actions, marginal_success
from e2brick_plus.decisions import graph_from_payload


def checked_protocol(run):
    reg=read(run/'COHORT_REGISTRATION.json')
    for name,digest in reg['bindings'].items():
        if sha(Path(name))!=digest:
            raise ValueError(f'cohort binding changed: {name}')
    return reg['protocol']


def source_code():
    return [Path(__file__), *[ROOT/'scripts'/name for name in ('policy_campaign_runtime.py','policy_campaign_direction.py')],
            *[ROOT/'src/e2brick_plus'/name for name in ('attachment_policy.py','next_model.py','refined_decision.py',
                                                       'future_mechanics.py','geometry_generation.py')]]


def collect(run, runtime, rows):
    dest=run/'train'
    dest.mkdir(exist_ok=True)
    for r in rows:
        sid=r['case']['source_id']
        eps=runtime.episodes(r)
        for seed in runtime.spec['seeds']:
            path=dest/f'{sid}_{seed}.json'
            if path.exists():
                continue
            bank=runtime.bank()
            trialset=[]
            for ep in (None,*eps):
                for early in (True,False):
                    value=runtime.run_fork(r,seed,arm='collect',bank=bank,forced=ep,early=early,episodes=eps)
                    trialset.append(value)
            atomic_dump(path,dict(source=sid,family=r['case']['group_id'],seed=seed,eligible_history_ids=r['eligible_history_ids'],
                                  arms=trialset))
            print('TRAIN',sid,seed,[(v['operation'],v['goal']) for v in trialset],flush=True)


def labels(run, runtime, rows):
    vectors, manifest = [], []
    families={}
    with torch.inference_mode():
        for r in rows:
            sid=r['case']['source_id']
            family=r['case']['group_id']
            families[sid]=family
            g,p=map(graph_from_payload,(r['fork'],r['parent']))
            mask=available_actions(g,p,runtime.spec['checks']-1)
            for seed in runtime.spec['seeds']:
                path=run/'train'/f'{sid}_{seed}.json'
                raw=read(path)
                for index, outcome in enumerate(raw['arms']):
                    trial=outcome['trial']
                    test=trial['initial_check']
                    if not test or test['status']!='PASS':
                        continue
                    mechanics=test['receipt']
                    ep=runtime.memory.get(outcome['episode'])
                    features=runtime.inputs.prepare(g,r['caption'],ep,mechanics=mechanics)
                    vectors.append(runtime.frozen.representation(features,utility=True).cpu())
                    manifest.append(dict(source=sid,family=family,seed=seed,early=outcome['early'],
                        episode=outcome['episode'],operation=outcome['operation'],status=outcome['goal'],
                        donor=None if ep is None else dict(source=ep['source_id'],family=ep['group_id'],id=ep['id']),
                        label=outcome['label'],op_mask=outcome['operation_mask'],availability=mask,
                        receipt=str(path.relative_to(run)), receipt_index=index))
    by_key={(m['source'],m['seed'],m['early'],m['episode']):i for i,m in enumerate(manifest)}
    pairs, yield_rows = [], []
    for i,r in enumerate(manifest):
        if r['episode'] is None:
            continue
        j=by_key[r['source'],r['seed'],r['early'],None]
        a,b=r['label'],manifest[j]['label']
        gain=None if a is None or b is None else a-b
        yield_rows.append(dict(episode_row=i,baseline_row=j,gain=gain,
                               changed_operation=r['operation']!=manifest[j]['operation']))
        if gain is not None:
            pairs.append((i,j,gain))
    atomic_dump(run/'CONSUMED_SUPERVISION.json',dict(rows=manifest,pairs=yield_rows,source_families=families))
    return torch.stack(vectors), manifest,pairs


def train(run,runtime,vectors,rows,pairs):
    ops=torch.tensor([ACTIONS.index(r['operation']) for r in rows])
    op_known=torch.tensor([r['op_mask'] for r in rows],dtype=torch.bool)
    observed=torch.tensor([r['label'] is not None for r in rows],dtype=torch.bool)
    y=torch.tensor([0. if r['label'] is None else float(r['label']) for r in rows])
    mask=torch.tensor([r['availability'] for r in rows])
    history=torch.tensor([r['episode'] is not None for r in rows])
    early=torch.tensor([r['early'] for r in rows])
    assert bool(mask[torch.arange(len(rows)),ops].all())
    assert bool(observed.any() and op_known.any()) and pairs
    pair_index=torch.tensor([(i,j) for i,j,_ in pairs],dtype=torch.long)
    effect=torch.tensor([v for _,_,v in pairs],dtype=torch.float32)
    inputs=(vectors,mask,history,early)
    conditional=(ops<3) & observed
    models, stats = {}, {}
    for seed in runtime.spec['fit_seeds']:
        torch.manual_seed(seed)
        head=AttachmentValue(vectors.shape[-1])
        optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.05)
        for _ in range(runtime.spec['fit_updates']):
            p,q=head(*inputs)
            marginal=marginal_success(p,q)
            execution_loss=F.cross_entropy(p[op_known],ops[op_known])
            conditional_loss=F.binary_cross_entropy_with_logits(q[conditional,ops[conditional]],y[conditional])
            marginal_loss=F.binary_cross_entropy(marginal[observed],y[observed])
            difference=marginal[pair_index[:,0]]-marginal[pair_index[:,1]]
            paired_loss=F.smooth_l1_loss(difference,effect,beta=.2)
            loss=execution_loss+conditional_loss+marginal_loss+paired_loss
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            p,q=head(*inputs)
            marginal=marginal_success(p,q)
        models[seed]=head
        stats[seed]=dict(updates=runtime.spec['fit_updates'], final_loss=float(loss.detach()),
            observed_rows=int(observed.sum()), operation_rows=int(op_known.sum()), conditional_outcome_rows=int(conditional.sum()),
            observed_pairs=len(pairs), train_operation_accuracy=float((p[op_known].argmax(-1)==ops[op_known]).float().mean()),
            train_brier=float((marginal[observed]-y[observed]).square().mean()),
            training_example_visits=len(rows)*runtime.spec['fit_updates'])
    checkpoint=run/'attachment_policy.pt'
    torch.save(dict(width=vectors.shape[-1],decision_sha256=sha(REFINEMENT/'decision.pt'),
                    direction_weight=runtime.direction_weight,heads={k:m.state_dict() for k,m in models.items()}),checkpoint)
    runtime.load_weights(checkpoint)
    packed=torch.load(checkpoint,map_location='cpu',weights_only=True)
    gpu=[x.to(runtime.device) for x in inputs]
    with torch.inference_mode():
        for k,m in models.items():
            other=AttachmentValue(vectors.shape[-1]).eval()
            other.load_state_dict(packed['heads'][k])
            for x,y_hat in zip(m(*inputs),other(*inputs)):
                torch.testing.assert_close(x,y_hat,atol=0,rtol=0)
            for x,y_hat in zip(m.to(runtime.device)(*gpu),runtime.heads[k](*gpu)):
                torch.testing.assert_close(x,y_hat,atol=0,rtol=0)
    counts=Counter((m['operation'],m['status']) for m in rows)
    atomic_dump(run/'FIT.json',dict(checkpoint_sha256=sha(checkpoint),seed_metrics=stats,exact_reload_cpu_gpu=True,
                directions_weight=runtime.direction_weight,
                outcome_counts={f'{a}/{b}':n for (a,b),n in counts.items()},
                paired_effects=dict(Counter(str(gain) for _,_,gain in pairs))))
    print('FIT_COMPLETE', stats, flush=True)


def main(run):
    spec=checked_protocol(run)
    bind(run,'TRAIN',[run/'COHORT_REGISTRATION.json',*source_code()],
         dict(phase='balanced directional refit then natural native arms and execution/outcome head fitting',
              split='TRAIN'))
    rows=read(run/'COHORT.json')['cohort']['TRAIN']
    assert rows and all(r['case']['split']=='TRAIN' for r in rows)
    torch.set_num_threads(2)
    rt=Runtime(spec)
    direction=run/'DIRECTIONAL.json'
    if direction.exists():
        rt.direction_weight=read(direction)['fit']['weight']
    else:
        rt.direction_weight=run_direction(run,spec,rt.frozen,rt.inputs,rt.checker)
    collect(run,rt,rows)
    train(run,rt,*labels(run,rt,rows))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

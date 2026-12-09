"""Balanced world-frame directional refit and independent candidate permutations."""

from collections import Counter

import torch
from torch.nn import functional as F

from e2brick_plus.attachment_policy import signed_spatial_match
from e2brick_plus.decisions import graph_payload
from e2brick_plus.next_model import realize_candidate
from future_options_discover import atomic_dump
from next_model_refinement_cases import RESOURCES, addition, assembly


def cases(layouts, templates, model, inputs, checker):
    output = []
    with torch.inference_mode():
        for layout in layouts:
            for mirror in (1, -1):
                xy = {'A': (mirror * (-4-layout%5),layout%3),
                      'B': (mirror * (6+layout%7),4+layout%5)}
                def part(tower,z,color=1,pid=3003):
                    return (*xy[tower],z,color,pid)
                identity = ['A','B'] if layout%2 else ['B','A']
                observed = [part(name,0,pid=(3001 if name=='A' else 3003)) for name in identity]
                observed += [part(name,1) for name in identity]
                g = assembly(observed)
                initial = checker(g)
                assert initial['status']=='PASS'
                proposals = {name:realize_candidate(g,addition(observed,part(name,2,4)),0,4,RESOURCES)
                             for name in identity}
                checks = {name:checker(c.endpoint) for name,c in proposals.items()}
                assert all(v['status']=='PASS' for v in checks.values())
                x = {k:float(c.endpoint.transforms[-1,0,3]) for k,c in proposals.items()}
                left,right = sorted(identity,key=x.get)
                for template in templates:
                    for order in (identity, identity[::-1]):
                        entries=[]
                        for direction in ('left','right'):
                            text=template.format(side=direction)
                            cache={}
                            logits={k:float(model(inputs.prepare(g,text,None,proposals[k],initial),cache=cache)[0])
                                    for k in order}
                            signed={k:signed_spatial_match(g,proposals[k],text) for k in order}
                            chosen,other=(left,right) if direction=='left' else (right,left)
                            entries.append(dict(caption=text,logits=logits,signed=signed,target=chosen,other=other))
                        output.append(dict(layout=layout,mirror=mirror,order=order,world_x=x,
                            programs={k:c.program for k,c in proposals.items()}, checks=checks,
                            observed=graph_payload(g), entries=entries))
    return output


def run_direction(run, spec, model, inputs, checker):
    training = cases(spec['direction_train_layouts'],(
        'Place the red brick on the {side} tower.',
        'Raise the column on the {side} using one red brick.',
    ),model,inputs,checker)
    fresh = cases(spec['direction_eval_layouts'],(
        'Extend the post at the {side} of the scene with a crimson block.',
        'Install a scarlet brick above the upright on the {side}.',
        'The column on the {side} should get the red attachment.',
    ),model,inputs,checker)
    pairs = [entry for row in training for entry in row['entries']]
    response=lambda row,k: row[k][row['target']]-row[k][row['other']]
    old=torch.tensor([response(e,'logits') for e in pairs])
    interaction=torch.tensor([response(e,'signed') for e in pairs])
    residual=torch.nn.Parameter(torch.zeros(()))
    optimizer=torch.optim.AdamW([residual],lr=.08)
    for _ in range(160):
        loss=F.softplus(-4*(old+residual*interaction)).mean()+.003*residual.square()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scalar=float(residual.detach())
    unchanged=0.
    totals={}
    for panel in (training,fresh):
        for row in panel:
            for e in row['entries']:
                e['refit_logits']={k:score+scalar*e['signed'][k] for k,score in e['logits'].items()}
                e['signed_margins']={key:response(e,key) for key in ('logits','refit_logits')}
        for key in ('logits','refit_logits'):
            for a,b in zip(panel[::2],panel[1::2]):
                for x,y in zip(a['entries'],b['entries']):
                    unchanged=max(unchanged,max(abs(x[key][k]-y[key][k]) for k in x[key]))
    for key in ('logits','refit_logits'):
        n=Counter()
        for row in fresh[::2]:
            m=[e['signed_margins'][key] for e in row['entries']]
            n['pairs']+=1
            n['correct_reversal']+=all(v>=spec['directions']['tie'] for v in m)
            n['correct_individual']+=sum(v>=spec['directions']['tie'] for v in m)
            n['ties']+=sum(abs(v)<spec['directions']['tie'] for v in m)
        totals[key]=dict(n)
    atomic_dump(run/'DIRECTIONAL.json',dict(training=training,fresh=fresh, fit=dict(weight=scalar,updates=160,
        visits=len(pairs)*160,train_pairs=len(pairs)//2),fresh_results=totals,maximum_permutation_delta=unchanged))
    assert unchanged == 0.
    return scalar

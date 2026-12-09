"""Apply candidate-ranker controls in the unchanged v4 construction loop."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from e2brick_plus.connector_ranker import CandidateResidual, anchor_retained, connector_features, ground_request
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.future_experience import EpisodeIndex
from next_model_refinement_cases import RESOURCES
from policy_campaign_runtime import load_full_runtime
from stage15_common import read, sha


class VisibleInputs:
    def __init__(self, original):
        self.original=original

    def prepare(self,graph,caption,episode,candidate=None,mechanics=None):
        data=self.original.prepare(graph,caption,episode,candidate,mechanics)
        grounding=ground_request(graph,caption)
        data['request_geometry']=None
        data['request_status']=grounding.status
        if candidate is not None and grounding.site is not None:
            if anchor_retained(graph,candidate,grounding.site[0]):
                data['request_geometry']=connector_features(graph,candidate,grounding,RESOURCES)
            else:
                data['request_status']='ANCHOR_CHANGED'
        return data


def residual_vector(model, inputs, cache=None):
    geom=inputs.get('request_geometry')
    if geom is None:
        return None
    value=model.representation(inputs,cache=cache)
    return torch.cat((value,torch.as_tensor(geom,device=value.device)))


class AdaptedRanker:
    def __init__(self, frozen, arm, head):
        self.frozen,self.arm,self.head=frozen,arm,head
        self.applied=0
        self.fallback=Counter()

    def representation(self,*args,**kw):
        return self.frozen.representation(*args,**kw)

    def __call__(self,data,*,utility=False,cache=None):
        if utility:
            return self.frozen(data,utility=True,cache=cache)
        base,phys=self.frozen(data,cache=cache)
        request=data.get('request_geometry')
        if request is None:
            self.fallback[data['request_status']]+=1
            return base,phys
        self.applied+=1
        if self.arm=='connector_free':
            return 20*float(request[2])+0.01*torch.tanh(base),phys
        return base+self.head(residual_vector(self.frozen,data,cache)),phys


@contextmanager
def installed_ranker(runtime,arm,model):
    original=runtime.frozen,runtime.inputs
    adapter=None
    if arm!='original':
        adapter=AdaptedRanker(runtime.frozen,arm,model)
        runtime.frozen,runtime.inputs=adapter,VisibleInputs(runtime.inputs)
    try:
        yield adapter
    finally:
        runtime.frozen,runtime.inputs=original


def prefix_donors(runtime,row):
    observed=graph_from_payload(row['fork'])
    # No explicit query inventory mapping gives the observed prefix to the
    # inherited selector. Donor records retain their registered TRAIN inventories.
    scores=EpisodeIndex(list(runtime.memory.values()),{}).candidates(observed,row,runtime.spec['checks']-1)
    return [record for _,record,_ in scores[:2]]


def checked_arm(runtime,row,seed,arm,head,bank,*,fixed=False,forced=...):
    eps=prefix_donors(runtime,row)
    graph=graph_from_payload(row['fork'])
    grounding=ground_request(graph,row['caption'])
    with installed_ranker(runtime,arm,head) as adapter:
        trial=runtime.run_fork(row,seed,arm='full',episodes=eps,bank=bank,forced=forced,fixed_pool=fixed)
    event=next(iter(trial['trial']['events']),{})
    provisional=len(event.get('ranked',[]))
    completion=sum(len(call['rescored'])-1 for call in event.get('completions',[]))
    calls=provisional+completion
    if adapter:
        assert adapter.applied+sum(adapter.fallback.values())==calls
    trial['ranker']=dict(arm=arm,grounding=grounding.status,site=grounding.site,
        provisional_scored=provisional,completion_scored=completion,
        applied=adapter.applied if adapter else 0,fallback=dict(adapter.fallback) if adapter else {},
        online_inventory_parts=list(graph.part_ids),eligible_donors=[ep['id'] for ep in eps])
    return trial


def load_edit_ranker(run):
    run=Path(run).resolve()
    plan=read(run/'COHORT_REGISTRATION.json')
    fit=read(run/'FIT.json')
    path=run/'ranker.pt'
    if sha(path)!=fit['checkpoint_sha256']:
        raise ValueError('edit ranker checkpoint changed')
    runtime=load_full_runtime(Path(plan['frozen_policy']))
    weights=torch.load(path,map_location='cpu',weights_only=True)
    if weights['v4_sha256']!=sha(Path(plan['frozen_policy'])/'attachment_policy.pt'):
        raise ValueError('edit ranker requires its frozen selector')
    head=CandidateResidual(weights['width']).to(runtime.device).eval().requires_grad_(False)
    head.load_state_dict(weights['head'],strict=True)
    return runtime,head

"""Native checked construction shared by supervised collection and campaign evaluation."""

from collections import Counter
from pathlib import Path

import torch
from bricknet.tree import i2id

from stage15_common import ROOT, connector, read, sha
from register_policy_campaign import REFINEMENT, V3
from register_operation_value import PILOT, load_profile, receipt
from run_operation_value import REALIZATION_ERRORS, downstream, matched_prompt
from train_next_model_prototype import TrialProxy, natural_episodes
from future_options_discover import config, decoding
from audit_operation_value import followup_status
from next_model_refinement_cases import RESOURCES
from stage16_v4_contract import retained
from e2brick_plus.adaptive_construction import pair_boundaries
from e2brick_plus.attachment_policy import (AttachmentSelector, AttachmentValue, installed_operation,
                                           signed_spatial_match)
from e2brick_plus.dataset import graph_fingerprint
from e2brick_plus.decisions import graph_from_payload, subgraph
from e2brick_plus.geometry_decoder import GeometryFeatures, load_geometry_decoder
from e2brick_plus.geometry_generation import generate_geometry_programs
from e2brick_plus.learning_data import solver_attempts_from_receipt
from e2brick_plus.next_model import Inputs, NextConstruction, realize_candidate
from e2brick_plus.operation_value import EpisodePolicy, OperationValue
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.refined_decision import GroundedDecision


class SignedInputs:
    def __init__(self, inherited, weight):
        self.inherited, self.weight = inherited, weight

    def prepare(self, graph, caption, episode, candidate=None, mechanics=None):
        result = self.inherited.prepare(graph,caption,episode,candidate,mechanics)
        result['direction_adjustment'] = self.weight*signed_spatial_match(graph,candidate,caption)
        return result


class Ranker:
    def __init__(self, frozen, early, reactive):
        self.frozen, self.early, self.reactive = frozen,early,reactive

    def __call__(self, features, *, cache=None):
        rank, physical = self.frozen(features,cache=cache)
        if self.reactive:
            rank = rank*0.
        elif features['direction_adjustment']:
            rank = rank+features['direction_adjustment']
        if not self.early and features['cut']:
            rank = rank-1000.
        return rank, physical


class NativeBank:
    """Cache identical calls inside one source/seed panel and charge them per arm."""
    def __init__(self, runtime):
        self.rt, self.cache = runtime, {}

    def sample(self, base, row, episode, match, site, cut, stage, seed):
        rt = self.rt
        prompt, target, tokens = matched_prompt(base,row,episode,site,cut,stage,match,rt.tokenizer)
        prefix = i2id(len(base.part_ids))
        key = graph_fingerprint(base),prompt,seed
        shared = key in self.cache
        if not shared:
            results, metadata = generate_geometry_programs(rt.native,rt.tokenizer,rt.geom.encode(base),
                                                           prompt+prefix,rt.decode,seed)
            programs = [b for v in results for b in pair_boundaries(prefix+v['text'],rt.spec['max_parts'])]
            self.cache[key] = programs, dict(metadata,prompt=prompt,cut=cut,seed=seed,generated_programs=programs,
                samples_requested=rt.spec['samples'], prompt_match_target=target,
                prompt_match_pass=target is None or target==tokens==metadata['prompt_tokens'])
        programs, metadata = self.cache[key]
        return programs,dict(metadata,cache_hit=shared)


class Runtime:
    def __init__(self, spec, device='cuda'):
        self.spec = spec
        self.pilot = read(PILOT/'inputs/protocol.json')
        self.profile = load_profile()
        self.decode = dict(decoding(self.pilot),samples_per_decision=spec['samples'],max_new_tokens=spec['max_tokens'])
        parent = Path(read(PILOT/'registered_manifest.json')['parent'])
        self.lang,self.tokenizer = load_decoder(ROOT,parent)
        self.geom = GeometryFeatures(connector(),RESOURCES,maximum_ports=40)
        self.inputs = Inputs(self.lang,self.tokenizer,self.geom)
        archived = torch.load(REFINEMENT/'decision.pt',map_location='cpu',weights_only=True)
        self.frozen = GroundedDecision(archived['width']).to(device).eval().requires_grad_(False)
        self.frozen.load_state_dict(archived['weights']['relational'])
        self.native,_ = load_geometry_decoder(ROOT,parent,checkpoint=REFINEMENT/'native',train=True)
        self.native.eval().requires_grad_(False)
        self.device,self.width = device,128
        self.memory = natural_episodes()
        old = torch.load(V3/'operation_heads.pt',map_location='cpu',weights_only=True)
        self.v3 = OperationValue(old['width']).to(device).eval().requires_grad_(False)
        self.v3.load_state_dict(old['weights']['operation'])
        self.heads = {}
        self.direction_weight = 0.

    def checker(self, graph):
        return receipt(graph,self.profile)

    def load_weights(self, path):
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['decision_sha256']!=sha(REFINEMENT/'decision.pt'):
            raise ValueError('trained head requires its frozen refinement encoder')
        self.direction_weight = state['direction_weight']
        for seed, weights in state['heads'].items():
            head = AttachmentValue(state['width']).to(self.device).eval().requires_grad_(False)
            head.load_state_dict(weights,strict=True)
            self.heads[int(seed)] = head
        return self

    def episodes(self, row):
        return [self.memory[s] for s in row['eligible_history_ids']]

    def bank(self):
        return NativeBank(self)

    def run_fork(self, row, seed, *, arm='full', fit_seed=None, bank=None, fixed_pool=False,
                 forced=..., early=None, episodes=None):
        """Execute the normal policy on a registered observed prefix and requested goal.

        row has case, caption, parent, fork, target and eligible_history_ids. The
        target is used for independent post-edit replay and never passed to a scorer.
        """
        spec=self.spec
        fit_seed = spec['primary_fit_seed'] if fit_seed is None else fit_seed
        bank = self.bank() if bank is None else bank
        episodes = self.episodes(row) if episodes is None else episodes
        protected,start = map(graph_from_payload,(row['parent'],row['fork']))
        early = (arm not in {'early_off','both_off','reactive_only','strong_resampling'}) if early is None else early
        use_episode = arm not in {'episode_off','both_off','reactive_only','strong_resampling'}
        reactive = arm=='reactive_only'
        v3=arm=='frozen_v3'
        ranker = Ranker(self.frozen,early,reactive)
        features = SignedInputs(self.inputs,0. if v3 else self.direction_weight)
        selector = None
        if v3:
            selector = EpisodePolicy(self.frozen,self.v3,self.inputs,.01)
        elif forced is ...:
            selector = AttachmentSelector(self.frozen,self.heads[fit_seed],self.inputs,spec['abstention_margin'],early)
        selected = forced if use_episode else None
        # Remove the requested goal receipt and donor inventory before entering the loop.
        working_row = {'case':row['case'], 'caption':row['caption']}
        loop=NextConstruction(ROOT,dict(config(self.pilot),maximum_decisions=1),
                              TrialProxy(),sampler=None,checker=self.checker)
        loop.reset(checks=spec['checks'],wall=spec['wall_s'])
        calls = []
        reserved_tokens = 0

        def sample(base,ep,site,cut,stage,seed_block,shared_pool=False):
            nonlocal reserved_tokens
            attempted = reserved_tokens+spec['samples']*spec['max_tokens']
            if (not loop.available() or len(calls)>=spec['max_calls'] or attempted>spec['total_tokens'] or
                    (stage=='complete' and sum(c['stage']=='complete' for c in calls)>=spec['max_completions'])):
                return [],dict(status='LIMIT', generated_tokens=0,prompt='',cut=cut,generated_programs=[])
            other = next((x for x in episodes if ep is not None and x['id']!=ep['id']),None)
            programs,meta = bank.sample(base,working_row,ep,other,site,cut,stage,seed_block)
            reserved_tokens = attempted
            calls.append(dict(meta,stage=stage,shared_fixed_pool=shared_pool))
            return programs,meta

        def pool(graph,row,ep,seed_block):
            candidates, ordinary, discarded, seen = [],None,[],set()
            spec_cut = min(1,len(graph.part_ids)-len(protected.part_ids))
            for cut in range(spec_cut+1):
                base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
                seeds=[seed_block,seed_block+313] if arm=='strong_resampling' and cut==0 and not fixed_pool else [seed_block]
                for generation_seed in seeds:
                    samples,_=sample(base,None if fixed_pool else ep,None,cut,'propose',generation_seed,shared_pool=fixed_pool)
                    for proposal in samples:
                        key=cut,proposal['text']
                        if key in seen:
                            continue
                        seen.add(key)
                        try:
                            c=realize_candidate(graph,proposal['text'],cut,len(protected.part_ids),RESOURCES,
                                                proposal['synthetic_END'])
                        except REALIZATION_ERRORS as exc:
                            discarded.append(dict(program=proposal['text'],error=str(exc),cut=cut))
                            continue
                        candidates.append(c)
                        if not cut and ordinary is None:
                            ordinary=dict(program=c.program,site=c.site)
            return candidates,dict(ordinary_native_reference=ordinary,discarded=discarded,
                generated_tokens=sum(v['generated_tokens'] for v in calls),calls=list(calls))

        def complete(base,row,ep,candidate,seed_block):
            if fixed_pool or reactive:
                return [],dict(status='REPLAY_FIXED' if fixed_pool else 'REACTIVE_BASELINE', generated_tokens=0,prompt='',cut=candidate.cut)
            return sample(base,ep,candidate.site,candidate.cut,'complete',seed_block)

        trial=loop.construct_ranked(protected,start,working_row,[seed],pool,ranker,features,episodes if selector is not None else [],complete,
                                    fixed_episode=selected,episode_policy=selector)
        retained(row['parent'],trial['final_graph'])
        commit=trial['commits'][0] if trial['commits'] else None
        event=trial['events'][0] if trial['events'] else {}
        ordinary=event.get('proposals',{}).get('ordinary_native_reference')
        op=installed_operation(len(commit['removal_check_ids']),commit['site'],ordinary,installed=True) if commit else 'no_edit'
        if commit and row.get('target'):
            later=downstream(graph_from_payload(commit['endpoint']),row['target'],self.checker)
            outcome=followup_status(later)
        else:
            later=None
            outcome=(trial['termination'] if not commit else 'NO_REGISTERED_TARGET')
        binary = (1 if outcome=='PASS' else 0 if outcome in {'NO_CHECKED_EDIT','UNREALIZED'} or
                  outcome.endswith('_FAIL') else None)
        trace=trial['operation_trace']
        if not early and op=='restore':
            assert any(t['operation']=='REMOVE_GENERATED_SUFFIX' for t in trace)
        ranked=event.get('ranked',[])
        installed_rank=None
        if commit:
            call=next(c for c in event['completions'] if c.get('installed_program')==commit['program'])
            key=call['rescored'][-1][1],len(commit['removal_check_ids'])
            installed_rank=next(i for i,c in enumerate(ranked,1) if (c['program'],c['cut'])==key)
        return dict(trial=trial,arm=arm,early=early,operation=op,episode=event.get('episode'),goal=outcome,label=binary,
                    operation_mask=trial['termination'] not in {'UNQUALIFIED','BUDGET'}, followup=later,
                    generated_tokens=sum(c['generated_tokens'] for c in calls),generation_calls=calls,
                    checker_requests=len(trace),solver_attempts=sum(solver_attempts_from_receipt(t['receipt']) for t in trace),
                    removal_checks=sum(t['operation']=='REMOVE_GENERATED_SUFFIX' for t in trace),rank=installed_rank)


def load_full_runtime(run):
    """Load a completed campaign's full native runtime for a new fork."""
    run=Path(run).resolve()
    registration=read(run/'COHORT_REGISTRATION.json')
    checkpoint=run/'attachment_policy.pt'
    fit=read(run/'FIT.json')
    if sha(checkpoint)!=fit['checkpoint_sha256']:
        raise ValueError('operation head checkpoint hash changed')
    return Runtime(registration['protocol']).load_weights(checkpoint)

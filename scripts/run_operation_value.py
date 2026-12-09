"""Collect matched TRAIN data, fit both heads, and run the registered experiments."""

from collections import Counter
from pathlib import Path
import random
import sys

from stage15_common import ROOT, connector, read, sha
from register_operation_value import REFINEMENT, SPEC, load_profile, receipt
from collect_next_model_refinement import PILOT, SPEC as REFINEMENT_SPEC
from future_options_discover import atomic_dump, config, decoding
from next_model_refinement_cases import RESOURCES, addition, assembly, check_followup
from operation_value_receipts import OPERATIONS, ROLES, reconstruct
from pair_future_options import bind
from stage16_v4_contract import retained
from train_next_model_prototype import TrialProxy, natural_episodes
from train_next_model_refinement import prompt_for

from bricknet.tree import ParseError, i2id
from e2brick_plus.adaptive_construction import pair_boundaries
from e2brick_plus.completion import ClauseVisual
from e2brick_plus.construction_budget import TrialVisual
from e2brick_plus.decisions import graph_from_payload, graph_payload, subgraph
from e2brick_plus.future_construction import FutureConstruction
from e2brick_plus.future_experience import EpisodeSampler
from e2brick_plus.geometry_decoder import GeometryFeatures, load_geometry_decoder
from e2brick_plus.geometry_generation import generate_geometry_programs
from e2brick_plus.interface_search import preserve_retained_edges
from e2brick_plus.next_model import Inputs, NextConstruction, realize_candidate
from e2brick_plus.operation_value import EpisodePolicy, OperationValue, operation_menu
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.refined_decision import GroundedDecision
from e2brick_plus.residual_decoder import ConstructionDecoder
import numpy as np
import torch

REALIZATION_ERRORS = (ParseError, ValueError, KeyError, TypeError, IndexError, AttributeError)


def verify_registration(run):
    registration = read(run/'EXPERIMENT_REGISTRATION.json')
    for path, fingerprint in registration['bindings'].items():
        if sha(Path(path))!=fingerprint:
            raise ValueError(f'registered binding changed: {path}')
    return registration['protocol']


def collect(run, cohort, memory, lang, tokenizer, spec, pilot, refine, checker):
    destination = run/'train'
    destination.mkdir(exist_ok=True)
    todo = [row for row in cohort if not (destination/f"TRAIN_FORK_{row['case']['source_id']}.json").exists()]
    if not todo:
        return sorted(destination.glob('TRAIN_FORK_*.json'))
    decoder = ConstructionDecoder(lang,'replay_lora')
    visual = ClauseVisual(ROOT,run,todo)
    for row in todo:
        sid = row['case']['source_id']
        ids = {'no_episode':None,'relevant':row['donors']['related'],'plausible':row['donors']['unrelated']}
        if not all(ids[r] in memory for r in ROLES[1:]):
            atomic_dump(destination/f'EXCLUDED_{sid}.json',dict(case=row['case'],reason='TWO_DISJOINT_DONORS_UNAVAILABLE'))
            continue
        arms = {}
        protected, start = map(graph_from_payload, (row['parent'],row['fork']))
        for role in ROLES:
            ep = memory.get(ids[role])
            match = memory.get(ids['plausible' if role=='relevant' else 'relevant']) if ep else None
            arms[role] = {}
            for op in OPERATIONS:
                sampler = EpisodeSampler(decoder,tokenizer,decoding(pilot),row,mode='forced',selected=ep,match=match)
                loop = FutureConstruction(ROOT,dict(config(pilot),maximum_decisions=refine['fork_horizon']),
                                          TrialVisual(visual),sampler=sampler,checker=checker)
                loop.reset(checks=refine['fork_checks'],wall=pilot['wall_seconds_per_arm'])
                arms[role][op] = loop.construct_from(protected,start,row,spec['train_seed'],forced=op)
        atomic_dump(destination/f'TRAIN_FORK_{sid}.json',
                    dict(row=row,fork=row['fork'],seed=spec['train_seed'],arms=arms,episode_ids=ids))
        print('Extra TRAIN',sid,flush=True)
    return sorted(destination.glob('TRAIN_FORK_*.json'))


def fit(run, frozen, inputs, branches, pairs, memory, paths, spec):
    states, targets, operations, menus, ids = [], [], [], [], []
    records = {b['provenance']['receipt_pointer']+'@'+b['source']:b for b in branches}
    forks = {r['row']['case']['source_id']:r for p in paths if (r:=read(p))}
    with torch.inference_mode():
        for p in pairs:
            if p['gain'] is None:
                continue
            fork = forks[p['source']]
            row = fork['row']
            decoded = graph_from_payload(fork['fork'])
            protected = graph_from_payload(row['parent'])
            branch = records[p['episode']['receipt_pointer']+'@'+p['source']]
            mechanics = branch['initial_receipt']
            menu = operation_menu(decoded,protected,branch['budget']['registered']['checks']-1)
            features = inputs.prepare(decoded,row['caption'],memory[p['donor']['id']],mechanics=mechanics)
            states.append(frozen.representation(features,utility=True).cpu())
            targets.append(p['gain'])
            operations.append(OPERATIONS.index(p['operation']))
            menus.append([menu[o]=='POSSIBLE' for o in OPERATIONS])
            ids.append(dict(source=p['source'],family=p['family'],operation=p['operation'],role=p['role']))
    # Stack outside inference mode so the constant states can be saved for backward.
    x, y, o, m = torch.stack(states), torch.tensor(targets), torch.tensor(operations), torch.tensor(menus)
    models, metrics = {}, {}
    for mode in ('operation','continuation'):
        only = mode=='continuation'
        torch.manual_seed(spec['fit_seed'])
        model = OperationValue(x.shape[-1],continuation_only=only)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        active = [i for i in range(len(ids)) if not only or operations[i]==0]
        if not active:
            raise ValueError('no observed TRAIN pairs for '+mode)
        rng = random.Random(spec['fit_seed'])
        batch_size = 6
        schedule = []
        while len(schedule)<spec['fit_updates']*batch_size:
            block = active.copy()
            rng.shuffle(block)
            schedule.extend(block)
        schedule = schedule[:spec['fit_updates']*batch_size]
        for offset in range(0,len(schedule),batch_size):
            i = schedule[offset:offset+batch_size]
            pred = model(x[i],o[i],m[i])
            # Unit-scale supervision for small absolute paired proxy increments.
            loss = torch.nn.functional.smooth_l1_loss(20*pred,20*y[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(x,o,m)
        metrics[mode] = dict(supervised_rows=len(active), updates=spec['fit_updates'], visits=len(schedule),
            consumed=[dict(ids[i],paired_gain=targets[i]) for i in schedule],
            train_common_continue_mae=float((prediction[o==0]-y[o==0]).abs().mean()),
            train_supervised_mae=float((prediction[active]-y[active]).abs().mean()))
        models[mode] = model
    checkpoint = run/'operation_heads.pt'
    torch.save(dict(width=x.shape[-1], frozen_decision_sha256=sha(REFINEMENT/'decision.pt'),
                    weights={k:v.state_dict() for k,v in models.items()}),checkpoint)
    saved = torch.load(checkpoint,weights_only=True,map_location='cpu')
    for name, old in models.items():
        fresh = OperationValue(saved['width'],continuation_only=name=='continuation').eval()
        fresh.load_state_dict(saved['weights'][name],strict=True)
        with torch.no_grad():
            a,b = old(x,o,m),fresh(x,o,m)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        sweep = fresh.cuda()
        with torch.no_grad():
            device_args = x.cuda(),o.cuda(),m.cuda()
            torch.testing.assert_close(old.cuda()(*device_args),sweep(*device_args),rtol=0,atol=0)
        models[name]=sweep
    atomic_dump(run/'FIT_AND_RELOAD.json',dict(head_sha256=sha(checkpoint),exact_cpu_and_target_gpu_reload=True,
                 encoded_training_rows=ids,metrics=metrics))
    return models


def directional(run, model, inputs, spec, checker):
    rows = []
    wording = (
        'Add the red masonry block above the column nearer the {side} edge of the build.',
        'Use a single scarlet block to extend the column on your {side} as viewed along the fixed front.',
    )
    with torch.inference_mode():
        for layout in spec['diagnostic_layouts']:
            cache = {}
            for mirrored in (False,True):
                sign = -1 if mirrored else 1
                positions = {'A':(sign*(-7-layout%5),2+layout%4), 'B':(sign*(3+layout%7),5+layout%3)}
                def part(tower,z,color=1,pid=3003):
                    return (*positions[tower],z,color,pid)
                observed = [part('A',0,pid=3001),part('B',0),part('A',1),part('B',1)]
                graph = assembly(observed)
                mechanics = checker(graph)
                assert mechanics['status']=='PASS'
                candidates = {name:realize_candidate(graph,addition(observed,part(name,2,4)),0,4,RESOURCES)
                              for name in positions}
                coords = {name: c.endpoint.transforms[-1,:3,3].tolist() for name,c in candidates.items()}
                checks = {name:checker(c.endpoint) for name,c in candidates.items()}
                assert all(v['status']=='PASS' for v in checks.values())
                left,right = sorted(positions,key=lambda key:coords[key][0])
                for template in wording:
                    for reversed_order in (False,True):
                        order = ['B','A'] if reversed_order else ['A','B']
                        results = {}
                        for side in ('left','right'):
                            caption = template.format(side=side)
                            scores = {name:float(model(inputs.prepare(graph,caption,None,candidates[name],mechanics),
                                                      cache=cache)[0]) for name in order}
                            margin = scores[left]-scores[right]
                            results[side]=dict(caption=caption,rank_by_action=scores,margin_left_minus_right=margin,
                                winner=('TIE' if abs(margin)<spec['decision_tie'] else max(scores,key=scores.get)),
                                expected=left if side=='left' else right)
                        rows.append(dict(layout=layout,mirrored_x=mirrored,order=order,coordinates_ldu=coords,
                            mechanics=mechanics,first_checks=checks,observed=graph_payload(graph),
                            programs={name:c.program for name,c in candidates.items()},
                            margin_change=results['right']['margin_left_minus_right']-results['left']['margin_left_minus_right'],
                            results=results))
    idx = len(rows)
    assert idx == 8*len(spec['diagnostic_layouts'])
    order_pairs=[(a,b) for a,b in zip(rows[::2],rows[1::2])]
    maximum = max(abs(a['results'][s]['rank_by_action'][k]-b['results'][s]['rank_by_action'][k])
                  for a,b in order_pairs for s in ('left','right') for k in 'AB')
    score = Counter()
    for row in rows[::2]:
        left,right = (row['results'][s] for s in ('left','right'))
        score['left_correct'] += left['winner']==left['expected']
        score['right_correct'] += right['winner']==right['expected']
        score['correct_reversal'] += left['winner']==left['expected'] and right['winner']==right['expected']
        score['left_preferred_for_both'] += left['winner']==right['winner']==left['expected']
        score['right_preferred_for_both'] += left['winner']==right['winner']==right['expected']
        score['ties'] += sum(v['winner']=='TIE' for v in (left,right))
        score['caption_moves_margin_correctly'] += row['margin_change']<0
    mirrors = [(a,b) for start in range(0,len(rows),8) for a,b in zip(rows[start:start+4:2],rows[start+4:start+8:2])]
    mirror_direction = Counter()
    for a,b in mirrors:
        for side in ('left','right'):
            aw,bw = a['results'][side]['winner'],b['results'][side]['winner']
            if 'TIE' in (aw,bw):
                mirror_direction['ties'] += 1
            elif aw==bw:
                mirror_direction['same_tower_identity'] += 1
            else:
                mirror_direction['same_world_side'] += 1
    atomic_dump(run/'FROZEN_DIRECTIONAL.json',dict(rows=rows,independent_order_factors=idx,
        distinct_caption_pairs=idx//2,score=dict(score),paired_mirror_winner=dict(mirror_direction),
        maximum_order_delta=maximum,checkpoint_sha256=sha(REFINEMENT/'decision.pt')))


def matched_prompt(base,row,episode,site,cut,mode,comparison,tokenizer):
    prompt = prompt_for(base,row['caption'],episode,site,cut,mode)
    prefix = i2id(len(base.part_ids))
    count = lambda text: len(tokenizer.encode(text+prefix,add_special_tokens=False))
    target = None
    if episode is not None and comparison is not None:
        size = count(prompt)
        other = count(prompt_for(base,row['caption'],comparison,site,cut,mode))
        target = max(size,other)
        if size<target:
            before, suffix = prompt.rsplit('\nNEXT\n',1)
            gap = target-size
            for n in range(max(1,gap-3),gap+7):
                candidate = before+' .' * n+'\nNEXT\n'+suffix
                if count(candidate)==target:
                    prompt=candidate
                    break
    return prompt, target, count(prompt)


def execute(row,start,protected,seed,mode,episodes,heads,model,inputs,native,tok,geom,spec,pilot,checker):
    kind = mode if mode in heads else 'operation'
    context = {ep['id']:ep for ep in episodes}
    pair = tuple(context.get(row['donors'][key]) for key in ('related','unrelated'))
    forced = ... if mode in heads else pair[0] if mode=='forced_related' else pair[1] if mode=='matched_unrelated' else None
    decode = dict(decoding(pilot),max_new_tokens=spec['max_new_tokens'])
    loop = NextConstruction(ROOT,dict(config(pilot),maximum_decisions=spec['policy_decisions']),
                            TrialProxy(),sampler=None,checker=checker)
    loop.reset(checks=spec['checker_requests_per_arm'],wall=spec['wall_seconds_per_arm'])
    gen_calls = Counter()

    def sample(base,ep,site,cut,stage,used_seed):
        samples = spec['proposals_per_cut'] if stage=='propose' else spec['completions_per_call']
        comparison = next((ref for ref in pair if ref is not None and ep is not None and ref['id']!=ep['id']),None)
        prompt, intended, tokens = matched_prompt(base,row,ep,site,cut,stage,comparison,tok)
        if not loop.available() or (stage=='complete' and gen_calls[stage]>=spec['completion_calls_per_arm']):
            return [],dict(status='GENERATION_LIMIT',prompt=prompt,generated_tokens=0,cut=cut,generated_programs=[])
        gen_calls[stage] += 1
        prefix = i2id(len(base.part_ids))
        values, meta = generate_geometry_programs(native,tok,geom.encode(base),prompt+prefix,
                                                  dict(decode,samples_per_decision=samples),used_seed)
        programs = [b for v in values for b in pair_boundaries(prefix+v['text'],spec['max_new_parts'])]
        return programs,dict(meta,prompt=prompt,prompt_match_target=intended,
            prompt_length_matched=intended is None or (intended==tokens==meta.get('prompt_tokens')),
            cut=cut,generated_programs=programs, samples_requested=samples, seed=used_seed)

    def options(graph,row,ep,used_seed):
        candidates, calls, seen = [], [], set()
        for cut in range(min(spec['max_cut'],len(graph.part_ids)-len(protected.part_ids))+1):
            base = subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
            programs, meta = sample(base,ep,None,cut,'propose',used_seed)
            calls.append(meta)
            meta['unrealized'] = []
            for item in programs:
                key = cut,item['text']
                if key in seen:
                    continue
                seen.add(key)
                try:
                    candidates.append(realize_candidate(graph,item['text'],cut,len(protected.part_ids),RESOURCES,
                                                        item['synthetic_END']))
                except REALIZATION_ERRORS as exc:
                    meta['unrealized'].append(dict(program=item['text'],reason=str(exc)))
        # This is a post-generation semantic reference, absent from episode selection.
        ordinary = next((dict(program=c.program,site=c.site) for c in candidates if not c.cut),None)
        return candidates,dict(calls=calls,ordinary_native_reference=ordinary,
                               generated_tokens=sum(m['generated_tokens'] for m in calls))

    def completion(base,row,ep,candidate,used_seed):
        return sample(base,ep,candidate.site,candidate.cut,'complete',used_seed)

    policy = EpisodePolicy(model,heads[kind],inputs,spec['abstention_margin'])
    trial = loop.construct_ranked(protected,start,row,[seed],options,model,inputs,episodes,completion,
                                  fixed_episode=forced,episode_policy=policy)
    retained(row['parent'],trial['final_graph'])
    assert trial['counts'].get('checker_requests',0)<=spec['checker_requests_per_arm']
    commit = trial['commits'][0] if trial['commits'] else None
    event = trial['events'][0] if trial['events'] else {}
    ordinary = event.get('proposals',{}).get('ordinary_native_reference')
    ranked = event.get('ranked',[])
    installed = (len(commit['removal_check_ids']),commit['program']) if commit else None
    rank = next((i for i,v in enumerate(ranked,1) if (v['cut'],v['program'])==installed),None)
    if commit and rank is None:
        call = next(c for c in event['completions'] if c.get('installed_program')==commit['program'])
        rank = next(i for i,v in enumerate(ranked,1) if (v['cut'],v['program'])==
                    (installed[0],call['rescored'][-1][1]))
    proposed_operation = lambda cut, site: 'restore' if cut else 'continue' if ordinary and (
        None if ordinary['site'] is None else tuple(ordinary['site']))==(None if site is None else tuple(site)) else 'alternative'
    actual = proposed_operation(installed[0],commit['site']) if commit else None
    return dict(trial=trial, used_generation_calls=dict(gen_calls),selected_episode=event.get('episode'),
                selection=event.get('episode_decision'), installed=installed, actual_operation=actual,
                installed_parent_proposal_rank=rank, checked_removals=sum(
                    t['operation']=='REMOVE_GENERATED_SUFFIX' for t in trial['operation_trace']),
                installed_removals=installed[0] if installed else 0,
                candidate_operation_counts=dict(Counter(proposed_operation(r['cut'],r['site']) for r in ranked)),
                check_requests=len(trial['operation_trace']),
                solver_calls=sum(t['receipt'].get('physics',{}).get('solver_calls',0) for t in trial['operation_trace']))


def downstream(endpoint, goal, checker):
    site = tuple(goal['site'])
    for e in endpoint.edges:
        a,b = (int(e['a']),int(e['a_conn'])),(int(e['b']),int(e['b_conn']))
        if site not in (a,b) or str(e['family'])!='stud':
            continue
        child, child_port = b if a==site else a
        if (child_port==goal['child_port'] and endpoint.part_ids[child]==goal['part_id'] and endpoint.colors[child]==goal['color'] and
            np.allclose(endpoint.transforms[child],goal['pose'],atol=1e-4,rtol=0)):
            return dict(status='PASS',mode='EXACT_TARGET_ALREADY_INSTALLED',receipt=None,endpoint=None)
    follow, end = check_followup(endpoint,goal['program'],checker)
    return dict(status=follow['status'],mode='EXACT_REFERENCE_FOLLOWUP',receipt=follow,endpoint=end)


def candidate_oracle(start,protected,target,candidates,checker):
    distinct = {}
    for key in candidates:
        cut,program=key
        if key in distinct:
            continue
        item = realize_candidate(start,program,cut,len(protected.part_ids),RESOURCES)
        lineage = [subgraph(start,range(len(start.part_ids)-i)) for i in range(1,cut+1)]+list(item.boundaries)
        checks = [checker(graph) for graph in lineage]
        valid = all(r['status']=='PASS' for r in checks)
        later = downstream(item.endpoint,target,checker) if valid else dict(status='FIRST_EDIT_NOT_PASS',receipt=None)
        distinct[key] = dict(program=program,cut=cut,site=item.site,checks=checks,first_edit_pass=valid,
                             followup=later,endpoint=graph_payload(item.endpoint))
    return distinct


def execute_dev(run,cohort,memory,heads,model,inputs,native,tok,geom,spec,pilot,checker):
    destination = run/'dev'
    destination.mkdir(exist_ok=True)
    summaries = []
    for row in cohort:
        sid = row['case']['source_id']
        start,protected = map(graph_from_payload,(row['fork'],row['parent']))
        ep = [memory[r['id']] for r in row['donors']['rankings'][:2]]
        ep.extend(memory[k] for k in [row['donors']['related'],row['donors']['unrelated']]
                  if k and all(k!=e['id'] for e in ep))
        for seed in spec['dev_seeds']:
            path = destination/f'{sid}_{seed}.json'
            if path.exists():
                summaries.append(read(path)['summary'])
                continue
            evidence = {}
            keys = []
            for mode in spec['arms']:
                if mode in ('forced_related','matched_unrelated') and not all(row['donors'][k] for k in ('related','unrelated')):
                    evidence[mode] = dict(status='TWO_DONORS_UNAVAILABLE')
                    continue
                evidence[mode] = execute(row,start,protected,seed,mode,ep,heads,model,inputs,native,tok,geom,spec,pilot,checker)
                keys += [tuple(evidence[mode]['installed'])] if evidence[mode]['installed'] is not None else []
                for event in evidence[mode]['trial']['events']:
                    keys.extend((v['cut'],v['program']) for v in event['ranked'])
                    for call in event['completions']:
                        keys.extend((call['native']['cut'], program) for _,program in call['rescored'])
                print('DEV',sid,seed,mode,evidence[mode]['selected_episode'],evidence[mode]['actual_operation'],flush=True)
            oracle = candidate_oracle(start,protected,row['target'],keys,checker)
            diagnostic = ({'PASS','FAIL'} <= {r['followup']['status'] for r in oracle.values() if r['first_edit_pass']})
            arm_stats = {}
            for mode,arm in evidence.items():
                if 'trial' not in arm:
                    arm_stats[mode] = arm
                    continue
                trial = arm['trial']
                event = trial['events'][0] if trial['events'] else {}
                ranked = [(r['cut'],r['program']) for r in event.get('ranked',[])]
                completion = [(call['native']['cut'],p) for call in event.get('completions',[]) for _,p in call['rescored'][:-1]]
                availability = {}
                for stage,items in [('provisional',ranked),('completion',completion)]:
                    unique = list(dict.fromkeys(items))
                    availability[stage] = dict(distinct=len(unique),first_edit_pass=sum(oracle[k]['first_edit_pass'] for k in unique),
                        target_pass=sum(oracle[k]['followup']['status']=='PASS' for k in unique),
                        top_target_pass=(oracle[unique[0]]['followup']['status']=='PASS' if unique else None) if stage=='provisional' else None)
                if arm['installed'] is None:
                    status = trial['termination']
                    measurement = None
                else:
                    measurement = oracle[tuple(arm['installed'])]['followup']
                    assert oracle[tuple(arm['installed'])]['first_edit_pass']
                    status = measurement['status']
                arm['followup'] = measurement
                arm['candidate_availability'] = availability
                calls = [*event.get('proposals',{}).get('calls',[]),*[c['native'] for c in event.get('completions',[])]]
                arm_stats[mode] = dict(status=status, episode=arm['selected_episode'], edit=arm['actual_operation'],
                    checker_requests=arm['check_requests'], solver_calls=arm['solver_calls'],
                    installed_removals=arm['installed_removals'], checked_removals=arm['checked_removals'],
                    rank=arm['installed_parent_proposal_rank'], generated_tokens=trial['counts'].get('proposal_tokens',0)+
                      trial['counts'].get('completion_tokens',0), budget_termination=trial['termination'],
                    prompt_matching_checks=[dict(stage='completion' if i>=len(event.get('proposals',{}).get('calls',[]))
                        else 'proposal',cut=c['cut'],target=c.get('prompt_match_target'),actual=c.get('prompt_tokens'),
                        matched=c.get('prompt_length_matched')) for i,c in enumerate(calls)
                        if c.get('prompt_match_target') is not None and c['status']!='GENERATION_LIMIT'],
                    availability=availability)
            summary = dict(source=sid,family=row['case']['group_id'],seed=seed,diagnostic=diagnostic,arms=arm_stats,
                oracle_candidates=len(oracle),
                oracle_check_requests=sum(len(v['checks'])+(v['followup'].get('endpoint') is not None)
                                          for v in oracle.values()))
            atomic_dump(path,dict(summary=summary,target=row['target'],evidence=evidence,oracle=list(oracle.values())))
            summaries.append(summary)
    groups = {}
    for name, panel in [('all',summaries),('diagnostic',[v for v in summaries if v['diagnostic']])]:
        arms = {}
        for mode in spec['arms']:
            stats = [r['arms'][mode] for r in panel]
            arms[mode] = dict(status=dict(Counter(r['status'] for r in stats)),
                edit=dict(Counter(r.get('edit') or 'UNINSTALLED' for r in stats)),
                selected_history=sum(r.get('episode') is not None for r in stats),
                check_requests=sum(r.get('checker_requests',0) for r in stats),
                solver_calls=sum(r.get('solver_calls',0) for r in stats),
                generated_tokens=sum(r.get('generated_tokens',0) for r in stats),
                checked_removals=sum(r.get('checked_removals',0) for r in stats),
                installed_removals=sum(r.get('installed_removals',0) for r in stats),
                provisional_success_available=sum(r.get('availability',{}).get('provisional',{}).get('target_pass',0)>0 for r in stats),
                prompt_matches=dict(Counter(str(c['matched']) for r in stats for c in r.get('prompt_matching_checks',[]))))
        groups[name] = dict(denominator=len(panel),families=len({r['family'] for r in panel}),arms=arms)
    atomic_dump(run/'DEV_SUMMARY.json',dict(groups=groups,starts=summaries,requested_families=spec['dev_families']))


def main(run):
    spec = verify_registration(run)
    cohort = read(run/'COHORT.json')['cohort']
    pilot = read(PILOT/'inputs/protocol.json')
    refine = read(REFINEMENT_SPEC)
    profile = load_profile()
    checker = lambda graph:receipt(graph,profile)
    old_paths = sorted(REFINEMENT.glob('TRAIN_FORK_*.json'))
    memory = natural_episodes()
    budget = dict(checks=refine['fork_checks'],horizon=refine['fork_horizon'],
        wall_seconds=pilot['wall_seconds_per_arm'],samples_per_call=pilot['decision_samples'],max_new_tokens=112)
    branches,pairs = reconstruct(old_paths,memory,budget)
    assert len(branches)==63 and len(pairs)==42
    rollback = [b for role in ROLES for b in branches if b['source']=='63734' and b['operation']=='restore' and b['role']==role]
    assert [round(x['final_proxy'],4) for x in rollback]==[.0912,.0603,.1072]
    atomic_dump(run/'RECONSTRUCTED_63.json',dict(branches=branches,pairs=pairs,source_63734_rollback=rollback))
    print('Verified 63 branches',dict(Counter(p['status'] for p in pairs)),flush=True)
    torch.set_num_threads(2)
    parent = Path(read(PILOT/'registered_manifest.json')['parent'])
    lang,tok = load_decoder(ROOT,parent)
    geom = GeometryFeatures(connector(),RESOURCES,maximum_ports=40)
    inputs = Inputs(lang,tok,geom)
    decision = torch.load(REFINEMENT/'decision.pt',map_location='cpu',weights_only=True)
    frozen = GroundedDecision(decision['width']).cuda().eval().requires_grad_(False)
    frozen.load_state_dict(decision['weights']['relational'],strict=True)
    reuse = run/'REUSED_TRAIN.json'
    if reuse.exists():
        for entry in read(reuse)['files']:
            current = run/'train'/Path(entry['original']).name
            assert sha(current)==sha(Path(entry['original']))==entry['sha256']
    extra_paths = collect(run,cohort['TRAIN'],memory,lang,tok,spec,pilot,refine,checker)
    new_branches,new_pairs = reconstruct(extra_paths,memory,budget)
    atomic_dump(run/'TRAIN_EXTENSION.json',dict(branches=new_branches,pairs=new_pairs))
    heads = fit(run,frozen,inputs,branches+new_branches,pairs+new_pairs,memory,old_paths+extra_paths,spec)
    directional(run,frozen,inputs,spec,checker)
    native,_ = load_geometry_decoder(ROOT,parent,checkpoint=REFINEMENT/'native',train=True)
    native.eval().requires_grad_(False)
    bind(run,'RUNTIME',[run/'EXPERIMENT_REGISTRATION.json',run/'operation_heads.pt',run/'COHORT.json'],
         {'family_and_target_registration_before_rollout':True,'generator':'frozen refinement',
          'score':'frozen refinement GroundedDecision','arms':spec['arms']})
    saved = run/'saved_starts'
    saved.mkdir(exist_ok=True)
    for path in old_paths:
        fork = read(path)
        sid = fork['row']['case']['source_id']
        row = dict(fork['row'],donors=dict(related=fork['episode_ids']['relevant'],unrelated=fork['episode_ids']['plausible']))
        ep = [memory[row['donors'][v]] for v in ('related','unrelated')]
        start,protected = map(graph_from_payload,(fork['fork'],row['parent']))
        for mode in heads:
            output = saved/f'{sid}_{mode}.json'
            if not output.exists():
                case = execute(row,start,protected,fork['seed'],mode,ep,heads,frozen,inputs,native,tok,geom,spec,pilot,checker)
                atomic_dump(output,case)
                print('Saved fork',sid,mode,case['selected_episode'],case['actual_operation'],flush=True)
    execute_dev(run,cohort['DEV'],memory,heads,frozen,inputs,native,tok,geom,spec,pilot,checker)
    verify_registration(run)
    print('All registered runtime arms finished',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

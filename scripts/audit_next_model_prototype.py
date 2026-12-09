#!/usr/bin/env python3
"""Verify the prototype trace and test history controls at exact token length."""
from collections import Counter
from pathlib import Path
import sys

import torch

from stage15_common import ROOT, connector, read, sha
from stage16_v4_contract import retained
from collect_next_model_prototype import PILOT, PROTOCOL
from future_options_discover import atomic_dump, state_profile
from pair_future_options import bind
from e2brick_plus.decisions import graph_from_payload, graph_payload
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.geometry_decoder import GeometryFeatures
from e2brick_plus.next_model import DecisionModel, Inputs, OldDecision, history_text, realize_candidate
from e2brick_plus.prefix_decoder import load_decoder
from bricknet.tree import i2id

RESOURCES = ROOT/'data/resources'


def pad_history(value,target,tokenizer):
    count = lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    gap = target-count(value)
    for marker in (' .', ' a', '\n0'):
        if gap == 0:
            return value
        for n in range(max(1,gap-2),gap+4):
            padded = value+marker*n
            if count(padded)==target:
                return padded
    raise ValueError('could not match history token length')


def main(run):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    fixtures = [r for r in read(run/'FIXTURES.json') if r['diagnostic']]
    text = [r for r in fixtures if r['kind']=='text']
    assert text[0]['current']==text[1]['current']
    assert [r['program'] for r in text[0]['candidates']]==[r['program'] for r in text[1]['candidates']]
    support = [r for r in fixtures if r['kind']=='support']
    assert support[0]['caption']==support[1]['caption'] and support[0]['current']!=support[1]['current']
    for r in support:
        for c in r['candidates']:
            assert c['first']['status']=='PASS'
            assert (c['later']['status']=='PASS')==(c['id']==r['expected'])
    env = read(PROTOCOL)
    profile = state_profile(PILOT,read(PILOT/'inputs/protocol.json'))
    natural = {r.stem.removeprefix('TRAIN_FORK_'):read(r) for r in run.glob('TRAIN_FORK_*.json')}
    consumed = read(run/'NATIVE_CONSUMED.json')
    for r in consumed:
        fork = natural[r['source_id']]
        name = next(k for k,v in fork['episode_ids'].items() if v==r['episode_id'])
        branch = fork['arms'][name]['restore']
        assert r['episode_id'] and r['removal_check_ids'] and r['addition_check_ids']
        assert 'Past goal:' in r['prompt'] and 'EXPERIENCE' in r['prompt']
        assert branch['commits'][0]['program']==r['target']
        for idx in r['removal_check_ids']+r['addition_check_ids']:
            receipt = branch['operation_trace'][idx]
            assert receipt['status']=='PASS' and receipt['installed']
    bind(run,'REVIEW',[Path(__file__),run/'FIXTURES.json',run/'decision.pt',run/'MATCHED_SCORES.json',
                       run/'NATIVE_CONSUMED.json',run/'PROTOTYPE_SUMMARY.json',
                       *sorted(run.glob('RUNTIME_*.json'))],
         {'conditioned_vs_absent':'primary directional fixture probe',
          'matched_history':'post-fit diagnostic; identical candidate geometry and history token count'})
    registry = read(PILOT/'registered_manifest.json')
    language,tok = load_decoder(ROOT,Path(registry['parent']))
    geo = GeometryFeatures(connector(),RESOURCES,maximum_ports=env['records']['maximum_fixture_ports_per_graph'])
    inputs = Inputs(language,tok,geo)
    state = torch.load(run/'decision.pt',weights_only=True,map_location='cuda')
    models={}
    for name in ('relational','pooled','old'):
        model = (OldDecision(state['old_width']) if name=='old' else
                 DecisionModel(state['text_width'],pooled=name=='pooled'))
        model=model.cuda().eval()
        model.load_state_dict(state['weights'][name])
        models[name]=model
    scores = []
    for r in (f for f in fixtures if f['kind']=='episode'):
        current = graph_from_payload(r['current'])
        histories = {k:r[k] for k in ('episode','irrelevant')}
        max_len = max(len(tok.encode(history_text(e),add_special_tokens=False)) for e in histories.values())
        cases = [realize_candidate(current,c['program'],c['cut'],4,RESOURCES) for c in r['candidates']]
        raw = {'fixture':r['id'],'expected':'restore','history_tokens':max_len,'matched_results':{}}
        for condition,e in histories.items():
            pad = pad_history(history_text(e),max_len,tok)
            equal_length = inputs.text(pad)
            assert len(equal_length[0])==max_len
            raw['matched_results'][condition]={'history_token_ids':equal_length[0],'models':{}}
            for name,model in models.items():
                cache = {}
                with torch.inference_mode():
                    values = []
                    for c in cases:
                        if name=='old':
                            result = model(OldDecision.features(current,c,4,r['caption']))
                        else:
                            pack = inputs.prepare(current,r['caption'],e,c,r['mechanics'])
                            pack['episode'] = equal_length
                            result = model(pack,cache=cache)
                        values.append(float(result[0]))
                margin = values[1]-values[0]
                raw['matched_results'][condition]['models'][name] = {
                    'scores_continue_restore':values,'restore_margin':margin,
                    'order':'TIE' if abs(margin)<.02 else 'restore' if margin>0 else 'continue'}
        scores.append(raw)
    roundtrips = {}
    d = next(r for r in fixtures if r['kind']=='episode')
    for path in sorted(run.glob('RUNTIME_*.json')):
        trial = read(path)
        assert trial['events'][0]['episode']==d['episode']['id']
        cursor = trial['initial_graph']
        for committed in trial['commits']:
            for cid in committed['removal_check_ids']+committed['check_ids']:
                step = trial['operation_trace'][cid]
                assert step['parent']==cursor and step['status']=='PASS' and step['installed']
                verdict = evaluate(graph_from_payload(step['endpoint']),RESOURCES,profile)
                assert verdict['status']=='PASS'
                retained(d['protected'],step['endpoint'])
                cursor = step['endpoint']
            assert cursor==committed['endpoint']
        assert cursor==trial['final_graph']
        original_goal = d['candidates'][1]['later_program'].splitlines()
        old_id = i2id(len(d['candidates'][1]['geometry']['part_ids']))
        original_goal[0] = i2id(len(cursor['part_ids']))+original_goal[0][len(old_id):]
        goal_p = '\n'.join(original_goal)+'\n'
        try:
            goal = realize_candidate(graph_from_payload(cursor),goal_p,0,4,RESOURCES)
            goal_receipt = evaluate(goal.endpoint,RESOURCES,profile)
        except ValueError as error:
            goal_receipt = {'status':'NOT_RUN','reason':str(error)}
        roundtrips[path.stem]={'installed_path_replayed':len(trial['commits']),
                              'requests':trial['counts']['checker_requests'],
                              'later_requested_attachment_program':goal_p,
                              'later_attachment_receipt':goal_receipt}
    atomic_dump(run/'REVIEW_VERIFICATION.json',
        {'schema':'next_model_lead_review_v1','authored_expected_reversals_verified':True,
         'natural_repair_targets_consumed':len(consumed),
         'natural_repair_source_counts':dict(Counter(r['source_id'] for r in consumed)),
         'same_length_episode_controls':scores,'runtime_roundtrips':roundtrips,
         'heldout_bricknet_opened':False,'protected_opened':False})
    print('REVIEW_VERIFIED',len(consumed),{k:v['later_attachment_receipt']['status']
                                          for k,v in roundtrips.items()},flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

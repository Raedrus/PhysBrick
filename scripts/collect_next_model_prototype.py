#!/usr/bin/env python3
"""Cross experience and installed-state edits on a bounded TRAIN slice."""
import argparse
from pathlib import Path
import time

from stage15_common import ROOT, read, sha
from stage16_v4_contract import digest, retained
from future_options_discover import atomic_dump, config, decoding, state_profile
from pair_future_options import bind, label

PILOT = ROOT / 'outputs/future_options/campaign_20261118T014532Z'
CORRECTED = ROOT / 'outputs/future_options/episode_correction_20261118T021555Z'
PROTOCOL = ROOT / 'experiments/next_model_v1/prototype.json'


def main(run):
    import torch
    from e2brick_plus.completion import ClauseVisual
    from e2brick_plus.construction_budget import TrialVisual
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.future_construction import FutureConstruction
    from e2brick_plus.future_experience import EpisodeIndex, EpisodeSampler
    from e2brick_plus.future_mechanics import evaluate
    from e2brick_plus.prefix_decoder import load_decoder
    from e2brick_plus.residual_decoder import ConstructionDecoder

    torch.set_num_threads(2)
    tick = time.monotonic()
    run.mkdir(parents=True, exist_ok=True)
    (run/'renders').mkdir(exist_ok=True)
    spec = read(PROTOCOL)['natural']
    p = read(PILOT/'inputs/protocol.json')
    registry = read(PILOT/'registered_manifest.json')
    rows = read(PILOT/'inputs/train.json')
    discovery = lambda sid: PILOT/'train'/f'{sid}_discovery.json'
    grown = [r for r in rows if read(discovery(r['case']['source_id']))['commit_records']]
    cases = grown[:spec['first_grown_origins']]
    target = next(r for r in grown if r['case']['source_id'] == spec['targeted_archived_repair_source'])
    if target not in cases:
        cases.append(target)
    inventory = {r['source_id']:r['inventory'] for r in read(Path(registry['assets'])/'inputs/TRAIN_sources.json')}
    memory = CORRECTED/'CORRECTED_TRAIN_EPISODES.json'
    bind(run,'COLLECTION',[Path(__file__), PROTOCOL, memory, PILOT/'inputs/train.json',
                           *[discovery(r['case']['source_id']) for r in cases]],
         {'cases':[r['case'] for r in cases], 'scope':'TRAIN, chronological first two grown plus one targeted prior repair',
          'arms':['no_episode','relevant','plausible'], 'edit':['continue','alternative_site','restore_1'],
          'stage16_status':read(ROOT/'outputs/stage16/V4_MAIN_LATEST.json')})
    index = EpisodeIndex(read(memory),inventory)
    profile = state_profile(PILOT,p)
    checker = lambda graph: evaluate(graph,ROOT/'data/resources',profile)
    language,tok = load_decoder(ROOT,Path(registry['parent']))
    decoder = ConstructionDecoder(language,'replay_lora')
    visual = ClauseVisual(ROOT,run,cases)
    cfg = dict(config(p),maximum_decisions=spec['horizon'])
    seed = spec['generation_seed']
    for row in cases:
        sid = row['case']['source_id']
        out = run/f'TRAIN_FORK_{sid}.json'
        if out.exists():
            continue
        assert row['case']['split']=='TRAIN'
        protected = graph_from_payload(row['parent'])
        start = read(discovery(sid))['commit_records'][0]['endpoint']
        retained(row['parent'],start)
        graph = graph_from_payload(start)
        options = [e for _,e,_ in index.candidates(graph,row,spec['checks']-1)[:2]]
        arms = {}
        episodes = {'no_episode':None,'relevant':options[0],'plausible':options[1]}
        for name,episode in episodes.items():
            result = {}
            for operation in ('continue','alternative','restore'):
                match = None if episode is None else options[1 if name=='relevant' else 0]
                sampler = EpisodeSampler(decoder,tok,decoding(p),row,mode='forced',
                                         selected=episode,match=match)
                runner = FutureConstruction(ROOT,cfg,TrialVisual(visual),sampler=sampler,checker=checker)
                runner.reset(checks=spec['checks'],wall=p['wall_seconds_per_arm'])
                branch = runner.construct_from(protected,graph,row,seed,forced=operation)
                retained(row['parent'],branch['final_graph'])
                result[operation] = branch
            arms[name] = result
        utilities = {role:label(arms['no_episode']['continue'], branches['continue'], p['preference_epsilon'])
                     for role,branches in arms.items()}
        first_meta = [arms[k]['continue']['events'][0]['generation'][0]['generation']
                      for k in ('relevant', 'plausible')]
        matched = (all(m['matching_prompt_length'] for m in first_meta)
                   and first_meta[0]['prompt_tokens']==first_meta[1]['prompt_tokens'])
        if not matched:
            for key in ('relevant','plausible'):
                utilities[key] = {'gain':None,'status':'PROMPT_LENGTH_MISMATCH'}
        atomic_dump(out,{'row':row,'protected_digest':digest(row['parent']),'fork_digest':digest(start),
          'fork':start,'seed':seed,'episode_ids':{k:e['id'] if e else None for k,e in episodes.items()},
          'utility':utilities,'arms':arms,'profile':profile})
        print('TRAIN_FORK',sid,{k:{a:len(b['commits']) for a,b in v.items()} for k,v in arms.items()},flush=True)
    print('COLLECTION_COMPLETE',time.monotonic()-tick,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    main(parser.parse_args().run.resolve())

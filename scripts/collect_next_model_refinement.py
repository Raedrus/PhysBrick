"""Collect cross-source interventions using the frozen pilot policy at all grown TRAIN starts."""
from pathlib import Path
import sys

import torch
from stage15_common import ROOT, read, sha
from stage16_v4_contract import retained
from collect_next_model_prototype import PILOT, CORRECTED
from future_options_discover import atomic_dump, config, decoding, state_profile
from pair_future_options import bind, label
from e2brick_plus.completion import ClauseVisual
from e2brick_plus.construction_budget import TrialVisual
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.future_construction import FutureConstruction
from e2brick_plus.future_experience import EpisodeIndex, EpisodeSampler
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.prefix_decoder import load_decoder
from e2brick_plus.residual_decoder import ConstructionDecoder

SPEC = ROOT/'experiments/next_model_v2/refinement.json'

def main(run):
    run.mkdir(parents=True, exist_ok=True)
    spec, protocol = read(SPEC), read(PILOT/'inputs/protocol.json')
    registry = read(PILOT/'registered_manifest.json')
    memory_path = CORRECTED/'CORRECTED_TRAIN_EPISODES.json'
    rows = read(PILOT/'inputs/train.json')
    discoveries = {r['case']['source_id']: PILOT/'train'/(r['case']['source_id']+'_discovery.json') for r in rows}
    cases = [r for r in rows if read(discoveries[r['case']['source_id']])['commit_records']]
    inventories = {r['source_id']: r['inventory'] for r in read(Path(registry['assets'])/'inputs/TRAIN_sources.json')}
    bank = EpisodeIndex(read(memory_path), inventories)
    bind(run,'COLLECTION',[SPEC,Path(__file__),memory_path,PILOT/'inputs/train.json',*discoveries.values()],
         {'sources':[r['case']['source_id'] for r in cases],'seed':spec['fork_seed']})
    torch.set_num_threads(2)
    model,tok = load_decoder(ROOT,Path(registry['parent']))
    decoder = ConstructionDecoder(model,'replay_lora')
    visual = ClauseVisual(ROOT,run,cases)
    profile = state_profile(PILOT,protocol)
    checker = lambda g:evaluate(g,ROOT/'data/resources',profile)
    for row in cases:
        sid = row['case']['source_id']
        path = run/f'TRAIN_FORK_{sid}.json'
        if path.exists():
            continue
        assert row['case']['split']=='TRAIN'
        start = read(discoveries[sid])['commit_records'][0]['endpoint']
        retained(row['parent'],start)
        graph, protected = graph_from_payload(start), graph_from_payload(row['parent'])
        short = bank.candidates(graph,row,spec['fork_checks']-1)[:2]
        episodes = {'no_episode':None,'relevant':short[0][1],'plausible':short[1][1]}
        arms={}
        for role,episode in episodes.items():
            other = None if episode is None else episodes['plausible' if role=='relevant' else 'relevant']
            if episode:
                assert episode['source_id'] != sid and episode['group_id'] != row['case']['group_id']
            arms[role]={}
            for op in ('continue','alternative','restore'):
                sampler=EpisodeSampler(decoder,tok,decoding(protocol),row,mode='forced',selected=episode,match=other)
                loop=FutureConstruction(ROOT,dict(config(protocol),maximum_decisions=spec['fork_horizon']),
                                        TrialVisual(visual),sampler=sampler,checker=checker)
                loop.reset(checks=spec['fork_checks'],wall=protocol['wall_seconds_per_arm'])
                branch=loop.construct_from(protected,graph,row,spec['fork_seed'],forced=op)
                retained(row['parent'],branch['final_graph'])
                arms[role][op]=branch
        utility={r:label(arms['no_episode']['continue'],v['continue'],spec['natural_preference_margin']) for r,v in arms.items()}
        meta=[arms[r]['continue']['events'][0]['generation'][0]['generation'] for r in ('relevant','plausible')]
        if not (all(m.get('matching_prompt_length') for m in meta) and meta[0]['prompt_tokens']==meta[1]['prompt_tokens']):
            for r in ('relevant','plausible'):
                utility[r]={'gain':None,'status':'PROMPT_LENGTH_MISMATCH'}
        atomic_dump(path,dict(row=row,fork=start,seed=spec['fork_seed'],arms=arms,utility=utility,
                    episode_ids={r:e['id'] if e else None for r,e in episodes.items()}))
        print('Collected',sid,flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

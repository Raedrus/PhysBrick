#!/usr/bin/env python3
"""Pre-decision natural fork discovery and frozen TRAIN episode collection."""
import argparse
import os
from pathlib import Path

from stage15_common import ROOT, read, sha
from stage15_common import dump

def atomic_dump(path, value):
    temporary = path.with_suffix(".tmp")
    dump(temporary, value)
    temporary.replace(path)


def config(protocol, *, strong=False):
    n = protocol['decision_samples'] * (2 if strong else 1)
    return {'maximum_chunk_parts': protocol['maximum_chunk_parts'], 'search_depth': 1,
            'maximum_decisions': protocol['fork_horizon'], 'candidate_attempts_per_decision': n,
            'accepted_cap': n, 'proposal_retries': 0, 'maximum_planning_pools': 1,
            'maximum_planning_checker_requests': 384, 'recovery_reserved_checker_requests': 12}


def decoding(protocol, *, strong=False):
    return {'max_context_tokens': 4096, 'max_new_tokens': 112, 'temperature': .7, 'top_p': .95,
            'samples_per_decision': protocol['decision_samples'] * (2 if strong else 1)}


def state_profile(run, protocol):
    profile = read(run / 'inputs/profile.json')
    profile['mass_registry'] = str(run / 'inputs/catalog_masses.json')
    return dict(profile, **protocol['physical_profile'])


def main(run, smoke=False):
    import torch
    from e2brick_plus.adaptive_construction import AdaptiveConstruction
    from e2brick_plus.completion import ClauseVisual
    from e2brick_plus.construction_budget import ColdVisualBudgetMixin, TrialVisual
    from e2brick_plus.future_mechanics import evaluate
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.geometry_generation import GeometrySampler
    from e2brick_plus.prefix_decoder import load_decoder
    from e2brick_plus.residual_decoder import ConstructionDecoder

    class Discovery(ColdVisualBudgetMixin, AdaptiveConstruction):
        pass

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    protocol = read(run / 'inputs/protocol.json')
    registry = read(run / 'registered_manifest.json')
    if smoke:
        live = read(ROOT / 'outputs/stage16/V4_STATUS.json')
        cases = [r for r in read(Path(live['qualification_run']) / 'inputs/cases.json')
                 if r['case']['source_id'] == protocol['smoke_source']]
        directory = run / 'smoke'
        directory.mkdir(exist_ok=True)
    else:
        cases = read(run / 'inputs/train.json')
        directory = run / 'train'
    cases = [r for r in cases if not (directory / (r['case']['source_id'] + '_discovery.json')).is_file()]
    if not cases:
        return
    assets = Path(registry['assets']) / 'inputs'
    profile = state_profile(run, protocol)
    checker = lambda g: evaluate(g, ROOT / 'data/resources', profile)
    decoder = tok = visual = sampler = None
    for row in cases:
        sid = row['case']['source_id']
        origin = graph_from_payload(row['parent'])
        receipt = checker(origin)
        if receipt['status'] == 'PASS':
            if sampler is None:
                language, tok = load_decoder(ROOT, Path(registry['parent']))
                decoder = ConstructionDecoder(language, 'replay_lora')
                sampler = GeometrySampler(decoder, tok, read(run / 'inputs/scaffold_bank.json'),
                                          read(assets / 'caption_vectors.json'), decoding(protocol))
                visual = ClauseVisual(ROOT, run, cases)
            engine = Discovery(ROOT, config(protocol), TrialVisual(visual), sampler=sampler, checker=checker)
            engine.reset(checks=protocol['pilot_budget'], wall=protocol['wall_seconds_per_arm'])
            engine.start_visual_budget(engine.visual, 0)
            raw = engine.construct(origin, row, protocol['seed_blocks'][0])
            raw['visual_usage'] = engine.visual.calls
            raw['cold_wall_seconds'] = engine.budget_seconds()
        else:
            raw = {'termination': 'PARENT_NOT_QUALIFIED', 'initial_check': receipt,
                   'commit_records': [], 'operation_trace': [], 'counts': {}}
        path = directory / (sid + '_discovery.json')
        raw.update(case=row['case'], qualification=receipt, seed=protocol['seed_blocks'][0],
                   status='COMPLETE', fit_eligible=not smoke, protocol_sha256=sha(run / 'inputs/protocol.json'))
        atomic_dump(path, raw)
        print('DISCOVERY', sid, receipt['status'], len(raw['commit_records']), raw['termination'],
              raw['counts'].get('checker_requests', 0), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    main(args.run.resolve(), args.smoke)

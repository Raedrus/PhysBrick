#!/usr/bin/env python3
"""Stage15 actual construction comparison on registered observed-only cases."""
from pathlib import Path
import gc
import importlib.util
import json
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stage15_common', ROOT / 'scripts/stage15_common.py')
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)


def main():
    import torch
    from e2brick_plus.stage9_io import read, dump, sha
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.completion import ClauseVisual
    from e2brick_plus.prefix_decoder import load_decoder
    from e2brick_plus.residual_decoder import ConstructionDecoder
    from e2brick_plus.geometry_decoder import GeometryFeatures, load_geometry_decoder
    from e2brick_plus.geometry_generation import GeometrySampler, GeometryLegacyConstruction
    from e2brick_plus.adaptive_construction import AdaptiveConstruction
    from e2brick_plus.construction_budget import ColdVisualBudgetMixin, TrialVisual
    class BudgetedLegacy(ColdVisualBudgetMixin, GeometryLegacyConstruction):
        pass
    class BudgetedAdaptive(ColdVisualBudgetMixin, AdaptiveConstruction):
        pass
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = read(ROOT / 'experiments/stage15_v1/protocol.json')
    smoke = '--smoke' in sys.argv
    train_smoke = '--train-cases' in sys.argv
    assert not train_smoke or smoke
    if smoke:
        cfg = dict(cfg, checker_requests_per_DEV_trial=48, DEV_wall_seconds=45,
                   maximum_decisions=2, search_depth=2, proposal_retries=1,
                   maximum_planning_pools=3, maximum_planning_checker_requests=24,
                   recovery_reserved_checker_requests=16)
    split = 'TRAIN' if train_smoke else 'DEV'
    assets = io.latest('ASSETS')
    run = io.new_run('smoke_construction' if smoke else 'dev')
    for name in (f'{split}_observed_cases.json', 'scaffold_bank.json', 'caption_vectors.json', 'profile.json', 'catalog_masses.json'):
        shutil.copyfile(assets / 'inputs' / name, run / 'inputs' / name)
    cases = read(run / 'inputs' / f'{split}_observed_cases.json')
    if smoke:
        cases = cases[:3]
    depths = cfg['training']['injection_depths']
    checkpoints = {str(d): io.latest(('SMOKE_' if smoke else '') + f'MODEL_DEPTH{d}') for d in depths}
    manifest = io.register(run, {'phase': split, 'smoke': smoke, 'protocol': cfg,
        'checkpoints': {k: str(v) for k, v in checkpoints.items()},
        'checkpoint_hashes': {k: {str(p.relative_to(v)): sha(p) for p in v.rglob('*')
                                  if p.is_file() and (p.suffix in ('.pt', '.safetensors') or p.name == 'geometry_config.json')}
                              for k, v in checkpoints.items()},
        'parent_sha256': sha(io.parent() / 'adapter_model.safetensors'),
        'target_graph_is_policy_input': False, 'DEV_fit': False})
    pointer = 'SMOKE_CONSTRUCTION' if smoke else 'DEV'
    io.pointer(pointer, run, 'REGISTERED')
    tick = time.monotonic()
    visual = ClauseVisual(ROOT, run, cases)
    features = GeometryFeatures(io.connector(), ROOT / 'data/resources')
    bank = read(run / 'inputs/scaffold_bank.json')
    mini = read(run / 'inputs/caption_vectors.json')
    profile = read(run / 'inputs/profile.json')
    profile['mass_registry'] = str(run / 'inputs/catalog_masses.json')
    done, setup = 0, {}
    expected = len(cases) * len(cfg['DEV_arms'])
    for design in ['parent'] + [f'depth{d}' for d in depths]:
        load_tick = time.monotonic()
        if design == 'parent':
            language, tok = load_decoder(ROOT, io.parent())
            model = ConstructionDecoder(language, 'replay_lora')
            arms = ['parent_legacy', 'parent_adaptive']
        else:
            depth = int(design[5:])
            model, tok = load_geometry_decoder(ROOT, io.parent(), checkpoint=checkpoints[str(depth)])
            arms = [f'{design}_adaptive'] + (['depth4_memory_off'] if depth == 4 else [])
        setup[design] = {'model_load_seconds': time.monotonic() - load_tick}
        for index, row in enumerate(cases):
            g = graph_from_payload(row['parent'])
            for arm in arms:
                trial_visual = TrialVisual(visual)
                seed = 350000 + index * 10000
                if arm == 'parent_legacy':
                    old_cfg = dict(cfg, maximum_chunk_parts=3, accepted_cap=4)
                    sampler = GeometrySampler(model, tok, bank, mini, cfg['decoder'])
                    engine = BudgetedLegacy(ROOT, old_cfg, model, tok, trial_visual, bank, mini, profile, sampler=sampler)
                    engine.reset(cfg['checker_requests_per_DEV_trial'], cfg['DEV_wall_seconds'])
                    engine.start_visual_budget(trial_visual, 0)
                    initial = engine.check(g)
                    if initial['status'] == 'PASS':
                        result = engine.construct(g, row, seed, lookahead=True)
                    else:
                        result = {'initial_graph': row['parent'], 'final_graph': row['parent'], 'decisions': [],
                                  'commit_records': [], 'commits': 0, 'termination': 'PARENT_NOT_QUALIFIED'}
                    result['initial_check'] = initial
                else:
                    sampler = GeometrySampler(model, tok, bank, mini, cfg['decoder'],
                                              feature_encoder=features if design != 'parent' else None,
                                              memory_off=arm == 'depth4_memory_off')
                    engine = BudgetedAdaptive(ROOT, cfg, trial_visual, profile, sampler=sampler)
                    engine.reset(checks=cfg['checker_requests_per_DEV_trial'], wall=cfg['DEV_wall_seconds'])
                    engine.start_visual_budget(trial_visual, 0)
                    result = engine.construct(g, row, seed)
                result.update(case=row['case'], caption=row['caption'], clauses=row['clauses'], arm=arm,
                              counts=dict(engine.counts), wall_seconds=time.monotonic() - engine.started,
                              budget_seconds=engine.budget_seconds(), decoder_config=dict(cfg['decoder']),
                              visual_usage={'calls': len(trial_visual.calls), 'unique_states': len(trial_visual.seen),
                                            'actual_seconds': sum(c['seconds'] for c in trial_visual.calls),
                                            'cold_seconds': sum(c['cold_seconds'] for c in trial_visual.calls),
                                            'scope': 'cold render/inference charged once per distinct state in each trial; repeated within-trial observations reuse its cache'})
                dump(run / 'raw' / (row['case']['id'] + '_' + arm + '.json'), result)
                done += 1
                print('CONSTRUCTION', done, '/', expected, arm, result['initial_check']['status'],
                      result['termination'], 'commits', result['commits'], 'checks', engine.counts['checker_requests'], flush=True)
                dump(run / 'PROGRESS.json', {'completed': done, 'expected': expected, 'arm': arm})
                del engine
                del sampler
        del model
        if design == 'parent':
            del language
        gc.collect()
        torch.cuda.empty_cache()
    dump(run / 'VISUAL_CACHE.json', {'scores': [{'source_id': sid, **value} for (_, sid), value in visual.cache.items()],
                                     'calls': visual.calls})
    receipt = {'status': 'COMPLETE', 'completed': done, 'expected': expected, 'seconds': time.monotonic()-tick,
               'model_setup': setup, 'sources_unchanged': io.unchanged(manifest), 'DEV_fit': False,
               'cost_contract': f"Shared visual cache hits charged cold-equivalent render/inference duration to the {cfg['DEV_wall_seconds']}s planning clock. Actual elapsed and logical budget times both saved; sequential arm blocks, no speed superiority claim."}
    dump(run / 'COLLECTION_RECEIPT.json', receipt)
    io.pointer(pointer, run, 'COMPLETE')
    print('CONSTRUCTION_COMPLETE', run, json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()

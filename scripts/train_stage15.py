#!/usr/bin/env python3
"""Matched source-balanced geometry decoder fits; no DEV targets are opened."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['BRICKNET_DATA'] = str(ROOT / 'data/resources')
os.environ['BRICKNET_CATALOG'] = 'v1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'


def source_balanced_sequence(pools, visits, seed):
    """A common deterministic source order with cycling examples per source.

    Every group appears once before any group is repeated. Example selection is
    also cycled so repeated source visits do not silently favor one cut.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    groups = sorted(pools)
    if not groups or any(not pools[group] for group in groups):
        raise ValueError('Training requires at least one example per group')
    used = Counter()
    examples = {group: list(rng.permutation(len(pools[group]))) for group in groups}
    sequence = []
    while len(sequence) < visits:
        for group in rng.permutation(groups):
            order = examples[group]
            sequence.append((str(group), int(order[used[group] % len(order)])))
            used[group] += 1
            if len(sequence) == visits:
                break
    return sequence


def graph_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    import numpy as np
    import torch
    from e2brick_plus.stage9_io import read, dump, sha
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.geometry_decoder import (GeometryFeatures, load_geometry_decoder,
                                             save_geometry_decoder, supervised_logits)
    spec = importlib.util.spec_from_file_location('stage15_common', ROOT / 'scripts/stage15_common.py')
    io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(io)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('depth', type=int, choices=(1, 4, 8))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = read(ROOT / 'experiments/stage15_v1/protocol.json')
    c = cfg['training']
    assert (c['lora_r'], c['lora_alpha']) == (16, 32), 'Stage15 factory uses the registered rank16/alpha32 adapter'
    effective_bridge_warmup = 1 if args.smoke else c['bridge_warmup_steps']
    tick = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    assets = io.latest('ASSETS')
    asset_manifest = read(assets / 'registered_manifest.json')
    assert io.unchanged(asset_manifest), 'Prepared runtime sources changed before fit'
    data_path = assets / 'TRAIN_examples.jsonl'
    assert sha(data_path) == asset_manifest['examples_sha256']
    sources = read(assets / 'inputs/TRAIN_sources.json')
    assert sha(assets / 'inputs/TRAIN_sources.json') == asset_manifest['inputs']['inputs/TRAIN_sources.json']
    expected_groups = {r['group_id'] for r in sources}
    source_groups = {r['source_id']: r['group_id'] for r in sources}
    assert all(r['development_split'] == 'TRAIN' for r in sources)
    assert len(expected_groups) == cfg['TRAIN_sources']
    pools, exclusions = defaultdict(list), []
    decoder, tokenizer = load_geometry_decoder(ROOT, io.parent(), train=True, seed=c['seed'],
                                               injection_layers=args.depth, width=c['width'],
                                               encoder_layers=c['encoder_layers'])
    context_limit = c['max_context_tokens']
    for data_index, line in enumerate(data_path.read_text().splitlines()):
        row = json.loads(line)
        assert row['split'] == 'TRAIN' and row['group_id'] in expected_groups
        assert source_groups[row['source_id']] == row['group_id']
        assert row['kind'] == 'STRUCTURAL_BOOTSTRAP'
        assert row['physics_certified_label'] is False and row['semantic_completion_label'] is False
        tokens = tokenizer.encode(row['prompt'] + row['target'], add_special_tokens=False)
        if len(tokens) > context_limit:
            exclusions.append({'data_index': data_index, 'source_id': row['source_id'], 'group_id': row['group_id'],
                               'reason': 'context_overflow', 'tokens': len(tokens)})
            continue
        row.update(data_index=data_index, geometry_digest=graph_digest(row['parent_graph']))
        pools[row['group_id']].append(row)
    missing = sorted(expected_groups - set(pools))
    assert not missing, f'Context filtering lost all examples for {len(missing)} TRAIN groups'
    steps = 2 if args.smoke else c['steps']
    sequence = source_balanced_sequence(pools, steps * c['gradient_accumulation'], c['seed'])
    kind = ('SMOKE_' if args.smoke else '') + f'MODEL_DEPTH{args.depth}'
    run = io.new_run(('smoke_' if args.smoke else '') + f'model_depth{args.depth}')
    # Runtime sources are frozen and verified; mutable analysis documents are
    # deliberately outside this source manifest.
    manifest = io.register(run, {'phase': 'TRAIN', 'injection_depth': args.depth, 'smoke': args.smoke, 'protocol': cfg,
                                'data': {str(data_path): sha(data_path)}, 'assets': str(assets),
                                'parent_sha256': sha(io.parent() / 'adapter_model.safetensors'),
                                'connector_sha256': sha(io.connector()), 'DEV_read': False,
                                'configured_bridge_warmup_steps': c['bridge_warmup_steps'],
                                'effective_bridge_warmup_steps': effective_bridge_warmup,
                                'checkpoint_selection': 'fixed final', 'new_preference_or_checked_training': False,
                                'source_balanced_schedule_sha256': hashlib.sha256(json.dumps(sequence).encode()).hexdigest()})
    io.pointer(kind, run, 'REGISTERED')
    dump(run / 'CONTEXT_EXCLUSIONS.json', exclusions)
    dump(run / 'SOURCE_COVERAGE.json', {'registered_groups': len(expected_groups), 'eligible_groups': len(pools),
                                       'missing_groups': missing, 'examples_per_group': dict(Counter(map(len, pools.values()))),
                                       'scheduled_group_visits': dict(Counter(g for g, _ in sequence))})
    feature_encoder = GeometryFeatures(io.connector(), ROOT / 'data/resources')
    feature_cache = {}

    def features(row):
        digest = row['geometry_digest']
        if digest not in feature_cache:
            feature_cache[digest] = feature_encoder.encode(graph_from_payload(row['parent_graph']))
        return feature_cache[digest]

    sample_group, sample_index = sequence[0]
    sample = pools[sample_group][sample_index]
    sample_features = features(sample)
    token = torch.as_tensor([tokenizer.encode(sample['prompt'], add_special_tokens=False)], device='cuda')
    comparison_start = token.shape[1] - 2
    decoder.eval()
    with torch.no_grad():
        frozen_path = decoder(token, memory=None, start=comparison_start).logits
        geometry_path = decoder(token, memory=decoder.memory(sample_features), start=comparison_start).logits
        bridge_error = float((frozen_path - geometry_path).abs().max())
        with decoder.language_model.disable_adapter():
            parent_path = decoder(token, memory=None, start=comparison_start).logits
        lora_error = float((frozen_path - parent_path).abs().max())
    assert bridge_error == 0. and lora_error == 0., (bridge_error, lora_error)
    dump(run / 'INITIALIZATION.json', {'geometry_max_logit_error': bridge_error, 'new_lora_max_logit_error': lora_error,
                                       'native_prompt_positions_preserved': True,
                                       'compared_prompt_position': int(comparison_start),
                                       'compared_target': 'same frozen Stage11 parent, before optimization'})
    del frozen_path, geometry_path, parent_path, token
    decoder.train()
    model_params = [p for name, p in decoder.language_model.named_parameters() if 'lora_' in name]
    assert model_params, 'The new rank16 LoRA must be enrolled before the geometry-only warmup ends'
    geometry_params = list(decoder.geometry_parameters())
    params = model_params + geometry_params
    assert {id(p) for p in model_params}.isdisjoint(id(p) for p in geometry_params)
    optimizer = torch.optim.AdamW([{'params': model_params, 'base_lr': c['learning_rate'], 'lr': c['learning_rate']},
                                  {'params': geometry_params, 'base_lr': c['bridge_learning_rate'], 'lr': c['bridge_learning_rate']}],
                                 weight_decay=c['weight_decay'])
    setup_seconds = time.monotonic() - tick
    setup_peak_allocated = torch.cuda.max_memory_allocated()
    setup_peak_reserved = torch.cuda.max_memory_reserved()
    tick = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    history, consumed = [], []
    with (run / 'TRAIN_LOG.jsonl').open('w') as log, (run / 'CONSUMED.jsonl').open('w') as visits:
        for step in range(steps):
            bridge_only = step < effective_bridge_warmup
            decoder.set_lora_trainable(not bridge_only)
            scale = min(1., (step + 1) / c['warmup_steps']) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / steps)))
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * scale
            optimizer.zero_grad(set_to_none=True)
            losses, tokens = [], 0
            for micro in range(c['gradient_accumulation']):
                group, index = sequence[step * c['gradient_accumulation'] + micro]
                row = pools[group][index]
                logits, targets = supervised_logits(decoder, tokenizer, row['prompt'], row['target'], features(row))
                loss = torch.nn.functional.cross_entropy(logits, targets)
                assert torch.isfinite(loss)
                (loss / c['gradient_accumulation']).backward()
                losses.append(float(loss.detach()))
                tokens += len(targets)
                visit = {'step': step + 1, 'micro': micro, 'source_id': row['source_id'], 'group_id': group,
                         'kind': row['kind'], 'data_run': str(assets), 'data_index': row['data_index'],
                         'geometry_digest': row['geometry_digest'], 'cut': row['cut'], 'variant': row['variant']}
                visits.write(json.dumps(visit) + '\n')
                consumed.append(visit)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
            assert math.isfinite(norm), 'Nonfinite parameter gradient'
            module_gradients = {}
            for name, module in [('encoder', decoder.encoder), *[(f'reader_{i}', r) for i, r in enumerate(decoder.readers)]]:
                squared = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
                module_gradients[name] = math.sqrt(float(torch.stack(squared).sum())) if squared else 0.
            lora_gradients = [p.grad.detach().float().square().sum() for p in model_params if p.grad is not None]
            module_gradients['new_lora'] = math.sqrt(float(torch.stack(lora_gradients).sum())) if lora_gradients else 0.
            assert all(math.isfinite(value) for value in module_gradients.values()), 'Nonfinite module gradient'
            optimizer.step()
            statistics = decoder.branch_statistics() if hasattr(decoder, 'branch_statistics') else {}
            value = {'step': step + 1, 'target_token_nll': float(np.mean(losses)), 'grad_norm': norm, 'tokens': tokens,
                     'geometry_only': bridge_only, 'module_gradient_norms': module_gradients,
                     'new_lora_parameters_with_gradient': len(lora_gradients),
                     'branch_statistics': statistics, 'seconds': time.monotonic() - tick}
            log.write(json.dumps(value) + '\n')
            log.flush()
            visits.flush()
            history.append(value)
            if (step + 1) % 16 == 0 or step + 1 == steps:
                dump(run / 'PROGRESS.json', value)
                print('FIT', args.depth, step + 1, '/', steps, 'NLL', round(value['target_token_nll'], 4),
                      'seconds', round(value['seconds'], 1), flush=True)
    # Warmup-only smoke still needs an adapter with its actual frozen weights.
    save_geometry_decoder(decoder, run)
    tokenizer.save_pretrained(run / 'adapter')
    torch.cuda.synchronize()
    group_visits = Counter(v['group_id'] for v in consumed)
    relative = decoder.branch_statistics() if hasattr(decoder, 'branch_statistics') else {}
    summary = {'status': 'FIXED_FINAL_SAVED', 'injection_depth': args.depth, 'smoke': args.smoke, 'steps': steps,
               'geometry_only_steps': min(steps, effective_bridge_warmup), 'examples_seen': len(consumed),
               'configured_bridge_warmup_steps': c['bridge_warmup_steps'],
               'effective_bridge_warmup_steps': effective_bridge_warmup,
               'LoRA_trainable_parameters': sum(p.numel() for p in model_params),
               'geometry_trainable_parameters': sum(p.numel() for p in geometry_params),
               'registered_TRAIN_groups': len(expected_groups), 'eligible_TRAIN_groups': len(pools),
               'consumed_TRAIN_groups': len(group_visits), 'source_visit_histogram': dict(Counter(group_visits.values())),
               'context_exclusions': len(exclusions), 'cached_observed_graphs': len(feature_cache),
               'first16_mean_nll': float(np.mean([v['target_token_nll'] for v in history[:16]])),
               'last16_mean_nll': float(np.mean([v['target_token_nll'] for v in history[-16:]])),
               'branch_statistics': relative, 'geometry_sha256': sha(run / 'geometry.pt'),
               'geometry_config_sha256': sha(run / 'geometry_config.json'),
               'adapter_sha256': sha(run / 'adapter/adapter_model.safetensors'),
               'setup_seconds': setup_seconds, 'fit_seconds': time.monotonic() - tick,
               'peak_gpu_allocated_bytes': max(setup_peak_allocated, torch.cuda.max_memory_allocated()),
               'peak_gpu_reserved_bytes': max(setup_peak_reserved, torch.cuda.max_memory_reserved()),
               'fit_peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
               'DEV_read': False, 'new_preference_or_checked_training': False,
               'physics_certified_labels': False, 'sources_unchanged': io.unchanged(manifest)}
    assert summary['sources_unchanged'], 'Runtime sources changed during fit'
    dump(run / 'SUMMARY.json', summary)
    io.pointer(kind, run, summary['status'])
    print('MODEL_COMPLETE', run, json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

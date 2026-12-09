#!/usr/bin/env python3
"""Register broader structural TRAIN and a fresh DEV cohort, without physics."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import hashlib
import importlib.util
import json
import lzma
import os
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['BRICKNET_DATA'] = str(ROOT / 'data/resources')
os.environ['BRICKNET_CATALOG'] = 'v1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'


class InventoryIndex:
    """Exact multiset Jaccard threshold queries using intersecting part postings.

    Size bounds reject impossible matches before accumulating intersections.
    No semantic or physical property enters this split-separation check.
    """
    def __init__(self, inventories=(), threshold=.8):
        self.threshold = threshold
        self.sizes = []
        self.postings = defaultdict(list)
        for inventory in inventories:
            self.add(inventory)

    def add(self, inventory):
        counts = Counter(int(x) for x in inventory)
        index = len(self.sizes)
        self.sizes.append(sum(counts.values()))
        for part, count in counts.items():
            self.postings[part].append((index, count))

    def near(self, inventory):
        counts = Counter(int(x) for x in inventory)
        size = sum(counts.values())
        intersections = defaultdict(int)
        for part, count in counts.items():
            for index, other_count in self.postings.get(part, ()):
                other_size = self.sizes[index]
                if self.threshold * size <= other_size <= size / self.threshold:
                    intersections[index] += min(count, other_count)
        return any(intersection / max(1, size + self.sizes[index] - intersection) >= self.threshold
                   for index, intersection in intersections.items())


def example_schedule(n):
    """One example for every distinct registered cut, alternating source orders."""
    return [(cut, index % 2) for index, cut in enumerate(sorted({4, max(4, n // 2), n - 1, n}))]


def historical_sources(root, rows):
    """Read only source-selection/observed-input manifests, never path pools.

    Inherit Stage14's complete source exclusion chain for fresh DEV. Historical
    DEV manifests also prevent accidental reuse when a pilot split differs from
    the original registered split.
    """
    from e2brick_plus.stage9_io import read, sha
    import numpy as np
    excluded, dev, receipts = set(), set(), {}

    def record(path):
        path = Path(path)
        receipts[str(path)] = sha(path)
        return read(path)

    def sources(path, all_excluded=False):
        path = Path(path)
        if not path.is_file():
            return
        for row in record(path):
            case = row.get('case', row)
            sid = str(case['source_id'])
            split = case.get('split', row.get('pilot_split', row.get('development_split')))
            if split == 'DEV':
                dev.add(sid)
            if all_excluded or split == 'DEV':
                excluded.add(sid)

    def latest(stage, kind='ASSETS'):
        path = root / f'outputs/stage{stage}/{kind}_LATEST.json'
        return Path(record(path)['run_directory']) if path.is_file() else None

    for stage in range(1, 15):
        run = latest(stage)
        if run is None:
            continue
        for name in ('DEV_observed_cases.json', 'DEV_sources.json', 'cohort.json'):
            sources(run / 'inputs' / name, stage == 10 and name == 'cohort.json')
        selection = run / 'SOURCE_SELECTION.json'
        if selection.is_file():
            excluded.update(str(x) for x in record(selection).get('excluded_prior_sources', ()))
    summary = root / 'outputs/stage7/STAGE7_SUMMARY.json'
    if summary.is_file():
        runs = record(summary)['runs']
        for split in ('TRAIN', 'DEV'):
            if split in runs:
                sources(Path(runs[split]) / 'inputs/cohort.json', True)
    canonical = root / 'outputs/stage6/CANONICAL_CONSTRUCTION.json'
    if canonical.is_file():
        sources(Path(record(canonical)['run_directory']) / 'inputs/cohort.json', True)
    connection = latest(6, 'CONNECTION')
    if connection is not None:
        for name in ('DEV_PAIR', 'DEV_PART'):
            path = connection / 'data' / f'{name}.npz'
            receipts[str(path)] = sha(path)
            with np.load(path, allow_pickle=False) as arrays:
                selected = {str(x) for x in arrays['provenance'][:, 1]}
            excluded.update(selected)
            dev.update(selected)
    by_source = {str(row['source_id']): row for row in rows}
    dev_groups = {by_source[s]['group_id'] for s in dev if s in by_source}
    excluded_groups = {by_source[s]['group_id'] for s in excluded if s in by_source}
    return excluded, excluded_groups, dev, dev_groups, receipts


def main():
    import numpy as np
    import torch
    from bricknet.graph import _graph_from_arrays
    from transformers import AutoTokenizer
    from e2brick_plus.stage9_io import read, dump, sha
    from e2brick_plus.backend import realize_graph
    from e2brick_plus.dataset import graph_fingerprint
    from e2brick_plus.decisions import graph_from_payload, graph_payload, seat_once, subgraph
    from e2brick_plus.prefix_program import source_order, target_program
    from e2brick_plus.semantic import local_model, sentence_embeddings
    from e2brick_plus.completion import caption_clauses
    spec = importlib.util.spec_from_file_location('stage15_common', ROOT / 'scripts/stage15_common.py')
    io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(io)
    torch.set_num_threads(2)
    tick = time.monotonic()
    cfg = read(ROOT / 'experiments/stage15_v1/protocol.json')
    c = cfg.get('data', cfg)
    count = c.get('TRAIN_sources', 2048)
    dev_count = c.get('DEV_sources', 48)
    minimum, maximum = c.get('parts_min', 6), c.get('parts_max', 32)
    seed = c.get('seed', cfg.get('cohort_seed', 'stage15_geometry_20261116'))
    key = lambda r: hashlib.sha256((str(seed) + r['group_id']).encode()).hexdigest()
    old = io.latest('ASSETS', 11)
    old_manifest = read(old / 'registered_manifest.json')
    assert sha(old / 'inputs/TRAIN_sources.json') == old_manifest['inputs']['inputs/TRAIN_sources.json']
    registration_path = ROOT / 'data/manifests/sft_registration/registration.json'
    registration = read(registration_path)
    assert registration['status'] == 'REGISTERED_SFT'
    assert all(sha(registration[k]['path']) == registration[k]['sha256'] for k in ('graphs', 'source_groups', 'captions'))
    rows = [json.loads(line) for line in Path(registration['source_groups']['path']).read_text().splitlines()]
    excluded, excluded_groups, historical_dev, dev_groups, history = historical_sources(ROOT, rows)
    by_source = {str(row['source_id']): row for row in rows}
    train = read(old / 'inputs/TRAIN_sources.json')
    assert len(train) == 512, 'The entire registered Stage11 TRAIN cohort must be retained'
    assert len({r['group_id'] for r in train}) == len(train)
    for row in train:
        registered = by_source[str(row['source_id'])]
        assert registered['development_split'] == row['development_split'] == 'TRAIN'
        assert row['group_id'] == registered['group_id'] and row['group_id'] not in dev_groups
        assert minimum <= len(row['inventory']) <= maximum
    groups = {r['group_id'] for r in train}
    catalog = io.latest('CATALOG', 8)
    available = {int(r['part_id']) for r in read(catalog / 'catalog.json')}
    with np.load(registration['graphs']['path'], allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    screen = Counter()
    # Inherited TRAIN-vs-historical-DEV inventory separation is observed-data
    # screening. Fresh DEV is separately checked against the entire new TRAIN.
    historical_inventories = []
    for sid in historical_dev:
        if sid in by_source:
            index = by_source[sid]['graph_index']
            historical_inventories.append(arrays['part_ids'][slice(*arrays['node_ptr'][index:index+2])])
    old_dev_index = InventoryIndex(historical_inventories)

    def select(row, split, inventory_index):
        i = row['graph_index']
        ns, es = slice(*arrays['node_ptr'][i:i+2]), slice(*arrays['edge_ptr'][i:i+2])
        ids = arrays['part_ids'][ns]
        if not minimum <= len(ids) <= maximum:
            screen[split + '_size'] += 1
            return None
        if not all(int(p) in available for p in ids):
            screen[split + '_catalog_geometry_or_mass'] += 1
            return None
        if inventory_index.near(ids):
            screen[split + '_inventory_near_other_split'] += 1
            return None
        graph = _graph_from_arrays(ids, arrays['colors'][ns], arrays['edge_kind'][es], arrays['edge_idx'][es],
                                   arrays['edge_yaw'][es], arrays['edge_flip'][es], arrays['edge_rot'][es], None)
        assert graph_fingerprint(graph) == row['graph_sha256']
        _, transforms = realize_graph(graph)
        if transforms is None:
            screen[split + '_unrealizable'] += 1
            return None
        try:
            graph, _ = seat_once(replace(graph, transforms=transforms), ROOT / 'data/resources')
            source_order(graph, ROOT / 'data/resources', 0)
            source_order(graph, ROOT / 'data/resources', 1)
        except (ValueError, OSError, KeyError):
            screen[split + '_floor_or_geometry'] += 1
            return None
        return {**row, 'pilot_split': split, 'inventory': [int(p) for p in ids], 'graph': graph_payload(graph)}

    for row in sorted((r for r in rows if r['development_split'] == 'TRAIN'), key=key):
        if len(train) == count:
            break
        if row['group_id'] in groups or row['group_id'] in dev_groups:
            continue
        selected = select(row, 'TRAIN', old_dev_index)
        if selected is not None:
            train.append(selected)
            groups.add(row['group_id'])
    assert len(train) == count, f'Only {len(train)} eligible TRAIN groups'
    train_index = InventoryIndex(r['inventory'] for r in train)
    dev, selected_dev_groups = [], set()
    for row in sorted((r for r in rows if r['development_split'] == 'DEV'), key=key):
        if len(dev) == dev_count:
            break
        if row['source_id'] in excluded or row['group_id'] in excluded_groups or row['group_id'] in selected_dev_groups:
            screen['DEV_prior_source_or_group'] += 1
            continue
        selected = select(row, 'DEV', train_index)
        if selected is not None:
            dev.append(selected)
            selected_dev_groups.add(row['group_id'])
    assert len(dev) == dev_count, f'Only {len(dev)} fresh DEV groups'
    assert groups.isdisjoint(selected_dev_groups | dev_groups)
    wanted = {5 * r['graph_index']: r for r in train + dev}
    with lzma.open(registration['captions']['path'], 'rt') as captions:
        for i, line in enumerate(captions):
            if i in wanted:
                wanted[i]['caption'] = json.loads(line)['caption']
            if i >= max(wanted):
                break
    mini = read(old / 'inputs/caption_vectors.json')
    texts = sorted({r['caption'] for r in train + dev} - set(mini))
    if texts:
        mini.update({s: v.tolist() for s, v in zip(texts, sentence_embeddings(ROOT, texts))})
    bank = [r for r in read(old / 'inputs/scaffold_bank.json') if r['split'] == 'TRAIN']
    assert not ({r['group_id'] for r in bank} & selected_dev_groups)
    run = io.new_run('assets')
    dump(run / 'inputs/TRAIN_sources.json', train)
    dump(run / 'inputs/scaffold_bank.json', bank)
    dump(run / 'inputs/caption_vectors.json', mini)
    for name in ('profile.json', 'catalog_masses.json'):
        shutil.copyfile(old / 'inputs' / name, run / 'inputs' / name)
    for split, selected in (('TRAIN', train), ('DEV', dev)):
        observed = []
        for row in selected:
            graph = graph_from_payload(row['graph'])
            order = source_order(graph, ROOT / 'data/resources', 0)
            parent = subgraph(graph, order[:cfg['prefix_parts']])
            case = {'id': 'geometry_' + row['source_id'] + '_prefix4', 'source_id': row['source_id'],
                    'group_id': row['group_id'], 'split': split, 'initial_components': len(parent.components)}
            observed.append({'case': case, 'caption': row['caption'], 'clauses': caption_clauses(row['caption']),
                             'parent': graph_payload(parent)})
        dump(run / 'inputs' / f'{split}_observed_cases.json', observed)
    decoder_cfg = cfg.get('decoder', read(ROOT / 'experiments/stage11_v1/protocol.json')['decoder'])
    tokenizer = AutoTokenizer.from_pretrained(local_model(ROOT, decoder_cfg.get('base', 'Qwen/Qwen3-0.6B')), local_files_only=True)
    context = cfg['training'].get('max_context_tokens', decoder_cfg.get('max_context_tokens', 4096))
    chunk = cfg.get('maximum_chunk_parts', decoder_cfg.get('maximum_chunk_parts', 6))
    exclusions, lengths, counts, coverage = [], [], Counter(), Counter()
    with (run / 'TRAIN_examples.jsonl').open('w') as output:
        for ri, row in enumerate(train):
            graph = graph_from_payload(row['graph'])
            for cut, variant in example_schedule(len(graph.part_ids)):
                order = source_order(graph, ROOT / 'data/resources', variant)
                parent = subgraph(graph, order[:cut])
                prompt_row = {'case': {'source_id': row['source_id'], 'group_id': row['group_id']}, 'caption': row['caption']}
                text = io.condition_prompt(parent, prompt_row, bank, mini, maximum=chunk)
                target = target_program(graph, order, cut, ROOT / 'data/resources', chunk)
                prompt_ids = tokenizer.encode(text, add_special_tokens=False)
                tokens = tokenizer.encode(text + target, add_special_tokens=False)
                assert tokens[:len(prompt_ids)] == prompt_ids
                if len(tokens) > context:
                    exclusions.append({'source_id': row['source_id'], 'group_id': row['group_id'], 'cut': cut,
                                       'variant': variant, 'reason': 'context_overflow', 'tokens': len(tokens)})
                    continue
                example = {'source_id': row['source_id'], 'group_id': row['group_id'], 'split': 'TRAIN',
                           'kind': 'STRUCTURAL_BOOTSTRAP', 'caption': row['caption'], 'cut': cut, 'variant': variant,
                           'source_parts': len(order), 'parent_graph': graph_payload(parent), 'prompt': text, 'target': target,
                           'tokens': len(tokens), 'prompt_tokens': len(prompt_ids), 'weight': 1.,
                           'physics_certified_label': False, 'semantic_completion_label': False}
                output.write(json.dumps(example) + '\n')
                lengths.append(len(tokens))
                counts['STOP' if target == 'STOP\n' else 'CONTINUE'] += 1
                coverage[row['group_id']] += 1
            if (ri + 1) % 128 == 0:
                print('PREPARED', ri + 1, '/', len(train), 'examples', sum(counts.values()), flush=True)
    missing_groups = sorted(groups - set(coverage))
    selection = {'sources': [{k: r[k] for k in ('source_id', 'group_id', 'development_split', 'graph_index', 'inventory')}
                              for r in train + dev], 'screened': dict(screen), 'excluded_prior_sources': sorted(excluded),
                 'excluded_prior_groups': sorted(excluded_groups), 'historical_DEV_sources': sorted(historical_dev),
                 'historical_DEV_groups': sorted(dev_groups), 'history_receipts': history,
                 'TRAIN_includes_all_Stage11_groups': True, 'physics_used_for_selection': False,
                 'fresh_DEV_inventory_threshold': .8, 'inventory_comparison': 'exact multiset inverted index with size bounds'}
    dump(run / 'SOURCE_SELECTION.json', selection)
    summary = {'status': 'ASSETS_READY' if not missing_groups else 'INCOMPLETE_GROUP_COVERAGE', 'TRAIN_sources': len(train),
               'TRAIN_groups': len(groups), 'DEV_sources': len(dev), 'DEV_groups': len(selected_dev_groups),
               'examples': sum(counts.values()), **dict(counts), 'covered_TRAIN_groups': len(coverage),
               'examples_per_group': dict(Counter(coverage.values())), 'missing_TRAIN_groups': missing_groups,
               'tokens': {'min': min(lengths), 'median': float(np.median(lengths)), 'max': max(lengths)},
               'context_exclusions': exclusions, 'screened': dict(screen), 'seconds': time.monotonic() - tick,
               'physics_certified_labels': False, 'DEV_targets_in_policy_inputs': False,
               'rendering_or_SigLIP_used': False, 'protected_evaluation_opened': False}
    dump(run / 'SUMMARY.json', summary)
    snapshot_paths = [ROOT / 'scripts/prepare_stage15.py', ROOT / 'scripts/stage15_common.py',
                      ROOT / 'experiments/stage15_v1/protocol.json']
    snapshot_paths += [ROOT / 'src/e2brick_plus' / (name + '.py') for name in
                       ('stage9_io', 'prefix_program', 'decisions', 'backend', 'dataset', 'semantic',
                        'forest_scaffold', 'adaptive_construction', 'forest_geometry', 'physics_bricknet', 'completion')]
    manifest = io.register(run, {'phase': 'SOURCE_AND_STRUCTURAL_REGISTRATION', 'protocol': cfg,
                                'registered_dataset': registration, 'registration_sha256': sha(registration_path),
                                'source_selection_sha256': sha(run / 'SOURCE_SELECTION.json'),
                                'examples_sha256': sha(run / 'TRAIN_examples.jsonl'), 'history_receipts': history,
                                'physics_used_for_selection': False}, paths=snapshot_paths)
    assert io.unchanged(manifest)
    assert not missing_groups, f'Context overflow removed every example for {len(missing_groups)} groups'
    io.pointer('ASSETS', run, summary['status'])
    print('ASSETS_READY', run, json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

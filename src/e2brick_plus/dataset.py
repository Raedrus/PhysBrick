"""Strict SFT graph/caption registration, without reading protected validation data."""
import hashlib
import json
import lzma
from collections import Counter
from pathlib import Path

import numpy as np
from bricknet.graph import _FIXED_ORIENTED, load_graphs
from bricknet.data import load_catalog, load_connector_list

from .backend import validate_graph


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_npz(path):
    """Validate CSR structure before calling the upstream loader (no pickle)."""
    with np.load(path, allow_pickle=False) as z:
        required = {'part_ids', 'colors', 'node_ptr', 'edge_ptr', 'edge_kind',
                    'edge_idx', 'edge_yaw', 'edge_flip', 'edge_rot'}
        if not required.issubset(z.files):
            raise ValueError('missing required NPZ arrays')
        arrays = {k: z[k] for k in required}
        n, e = len(arrays['part_ids']), len(arrays['edge_kind'])
        for key, end in [('node_ptr', n), ('edge_ptr', e)]:
            ptr = arrays[key]
            if ptr.ndim != 1 or ptr.dtype.kind not in 'iu' or len(ptr) < 2:
                raise ValueError(f'invalid {key}')
            if ptr[0] != 0 or ptr[-1] != end or (np.diff(ptr.astype(np.int64)) < 0).any():
                raise ValueError(f'invalid CSR offsets: {key}')
        if len(arrays['node_ptr']) != len(arrays['edge_ptr']):
            raise ValueError('graph/edge pointer length mismatch')
        shapes = {'part_ids': (n,), 'colors': (n,), 'edge_kind': (e,),
                  'edge_idx': (e, 4), 'edge_yaw': (e,), 'edge_flip': (e,), 'edge_rot': (e, 3)}
        for key, shape in shapes.items():
            if arrays[key].shape != shape:
                raise ValueError(f'invalid shape: {key}')
        for key in ['part_ids', 'colors', 'edge_kind', 'edge_idx']:
            if arrays[key].dtype.kind not in 'iu':
                raise ValueError(f'noninteger indices: {key}')
        if arrays['edge_flip'].dtype.kind != 'b':
            raise ValueError('edge_flip must be boolean')
        if (arrays['edge_kind'] < 0).any() or (arrays['edge_kind'] > 5).any():
            raise ValueError('unknown edge kind')
        for key in ['edge_yaw', 'edge_rot']:
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f'nonfinite values: {key}')
        if 'transforms' in z.files:
            if z['transforms'].shape != (n, 4, 4) or not np.isfinite(z['transforms']).all():
                raise ValueError('invalid transform batch')
        return len(arrays['node_ptr']) - 1


def graph_fingerprint(graph):
    """Exact ordered graph fingerprint; not an isomorphism/near-duplicate test."""
    payload = {'parts': graph.part_ids, 'colors': graph.colors,
               'edges': [{k: e[k].tolist() for k in graph.edges.dtype.names} for e in graph.edges],
               'transforms': None if graph.transforms is None else graph.transforms.tolist()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def register_sft(graphs_path, captions_path, output, *, family_map=None, fixture=False, resource_root=None):
    graphs_path, captions_path, output = map(Path, [graphs_path, captions_path, output])
    if 'val' in graphs_path.name.lower() or 'val' in captions_path.name.lower():
        raise ValueError('protected validation data are outside this development registration')
    n_graphs = validate_npz(graphs_path)
    graphs = load_graphs(graphs_path)
    if len(graphs) != n_graphs or not graphs:
        raise ValueError('graph count mismatch or empty dataset')
    catalog, connectors = load_catalog(), load_connector_list()
    missing_pids = ({pid for pid, stem in enumerate(catalog.id_to_stem)
                     if not (Path(resource_root)/'cvx'/(stem+'.cvx.obj')).is_file()}
                    if resource_root is not None else None)
    observed_parts, edge_family_counts = set(), Counter()
    missing_graphs = multi_component = ambiguous_fixed = empty_graphs = 0
    for i, graph in enumerate(graphs):
        check = validate_graph(graph)
        if check.status != 'PASS':
            raise ValueError(f'graph {i}: {check.reason}')
        observed_parts.update(graph.part_ids)
        edge_family_counts.update(graph.edges['family'].tolist())
        missing_graphs += missing_pids is not None and any(pid in missing_pids for pid in graph.part_ids)
        multi_component += len(graph.components) > 1
        empty_graphs += not graph.part_ids
        ambiguous_fixed += any(edge['family'] == 'fixed' and
            connectors[graph.part_ids[int(edge['a'])]][int(edge['a_conn'])][1] not in _FIXED_ORIENTED
            for edge in graph.edges)
    opener = lzma.open if captions_path.suffix == '.xz' else open
    with opener(captions_path, 'rt', encoding='utf-8') as f:
        captions = [json.loads(line) for line in f if line.strip()]
    if len(captions) != 5 * len(graphs):
        raise ValueError('SFT requires exactly five captions per graph in graph order')
    source_ids, raw_source_ids = [], []
    for i in range(len(graphs)):
        block = captions[5*i:5*i+5]
        ids = [row.get('id') for row in block]
        if any(type(value) not in (str, int) or (isinstance(value, str) and not value.strip()) for value in ids):
            raise ValueError('caption source ID must be a nonempty string or integer')
        if any(type(value) is not type(ids[0]) or value != ids[0] for value in ids):
            raise ValueError('caption source ID mismatch within graph block')
        if any(not isinstance(row.get('caption'), str) or not row['caption'].strip() for row in block):
            raise ValueError('empty or malformed caption')
        raw_source_ids.append(ids[0])
        source_ids.append(str(ids[0]))
    if len(set(source_ids)) != len(source_ids):
        raise ValueError('source ID occurs in multiple graph blocks')
    families = family_map or {source: source for source in source_ids}
    if any(source not in families or not isinstance(families[source], str) or not families[source]
           for source in source_ids):
        raise ValueError('family map must cover every source with a nonempty family name')
    # Union declared families with exact ordered duplicate graphs, preventing
    # conflicting family labels from putting an identical graph in both splits.
    parent = list(range(len(graphs)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(b)] = find(a)
    first_family, first_fingerprint = {}, {}
    fingerprints = [graph_fingerprint(g) for g in graphs]
    for i, (source, fingerprint) in enumerate(zip(source_ids, fingerprints)):
        for mapping, key in [(first_family, families[source]), (first_fingerprint, fingerprint)]:
            if key in mapping:
                union(mapping[key], i)
            else:
                mapping[key] = i
    group_members = {}
    for i, source in enumerate(source_ids):
        group_members.setdefault(find(i), []).append(source)
    group_ids = {leader: hashlib.sha256('\n'.join(sorted(members)).encode()).hexdigest()
                 for leader, members in group_members.items()}
    rows = []
    for i, (source, fingerprint) in enumerate(zip(source_ids, fingerprints)):
        group = group_ids[find(i)]
        # All captions, paths and augmentations must join this source assignment.
        split = 'DEV' if int(group[:8], 16) % 5 == 0 else 'TRAIN'
        rows.append({'graph_index': i, 'source_id': source, 'raw_source_id': raw_source_ids[i],
                     'source_family': families[source],
                     'group_id': group, 'development_split': split,
                     'graph_sha256': fingerprint, 'caption_rows': list(range(5*i, 5*i+5))})
    output.mkdir(parents=True, exist_ok=True)
    bindings = output / 'source_groups.jsonl'
    if bindings.exists() or (output / 'registration.json').exists():
        raise FileExistsError('registration outputs already exist; choose a new registration directory')
    bindings.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    manifest = {'status': 'FIXTURE_ONLY' if fixture else 'REGISTERED_SFT',
                'actual_official_dataset_verified': False,
                'source_assertion': 'synthetic_test_fixture' if fixture else 'user_supplied_SFT_files',
                'graphs': {'path': str(graphs_path.resolve()), 'sha256': sha256(graphs_path)},
                'captions': {'path': str(captions_path.resolve()), 'sha256': sha256(captions_path)},
                'graph_count': len(graphs), 'caption_count': len(captions),
                'coverage': {'parts': sum(len(g.part_ids) for g in graphs),
                    'edges': sum(len(g.edges) for g in graphs),
                    'unique_part_types': len(observed_parts), 'edge_families': dict(edge_family_counts),
                    'empty_graphs': empty_graphs, 'multi_component_graphs': multi_component,
                    'graphs_with_orientation_ambiguous_fixed_subtypes': ambiguous_fixed,
                    'graphs_with_missing_colliders': missing_graphs if missing_pids is not None else 'NOT_CHECKED',
                    'observed_part_types_without_colliders': sorted(catalog.id_to_stem[p] for p in observed_parts & missing_pids)
                        if missing_pids is not None else 'NOT_CHECKED'},
                'development_assignment_counts': dict(Counter(row['development_split'] for row in rows)),
                'group_count': len(group_members),
                'source_id_input_types': dict(Counter(type(value).__name__ for value in raw_source_ids)),
                'source_id_normalization': 'Integer IDs use decimal strings for path/source joins; raw JSON IDs retained.',
                'numeric_source_ids_match_graph_indices': all(type(value) is int and value == i for i, value in enumerate(raw_source_ids)),
                'source_groups': {'path': str(bindings.resolve()), 'sha256': sha256(bindings)},
                'split_rule': 'sha256(sorted_source_ids_in_union_group) mod 5; DEV=0',
                'near_duplicate_family_review': 'EXTERNAL_MAP_SUPPLIED' if family_map else 'PENDING',
                'unseen_part_split': 'NOT_DEFINED', 'training_ready': False,
                'physical_labels': 'NOT_PROVIDED', 'future_outcome_labels': 'NOT_PROVIDED'}
    (output / 'registration.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def verify_registered_sft(directory):
    """Verify current content bindings; a completion boolean alone is insufficient.

    The source review is a recorded human/agent provenance check, not a provider
    signature or an automatic claim that arbitrary input bytes are official.
    """
    directory = Path(directory)
    manifest_path = directory / 'registration.json'
    if not manifest_path.is_file():
        return {'status': 'PENDING', 'reason': 'registration_missing'}
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('status') != 'REGISTERED_SFT':
            return {'status': 'PENDING', 'reason': 'not_an_actual_data_registration'}
        for key in ['graphs', 'captions', 'source_groups']:
            bound = manifest[key]
            if sha256(bound['path']) != bound['sha256']:
                return {'status': 'INVALID', 'reason': f'{key}_hash_mismatch'}
        count = validate_npz(manifest['graphs']['path'])
        if count != manifest['graph_count'] or manifest['caption_count'] != 5 * count:
            return {'status': 'INVALID', 'reason': 'registered_counts_disagree'}
        groups = [json.loads(line) for line in Path(manifest['source_groups']['path']).read_text().splitlines()]
        if len(groups) != count or len({row['source_id'] for row in groups}) != count:
            return {'status': 'INVALID', 'reason': 'source_group_count_disagrees'}
        raw_path = directory / 'raw_inputs.json'
        if not raw_path.is_file():
            return {'status': 'PENDING', 'reason': 'raw_input_bindings_missing'}
        raw = json.loads(raw_path.read_text())
        if raw.get('fixture_only', False):
            return {'status': 'PENDING', 'reason': 'fixture_raw_inputs_are_not_actual_data'}
        for key in ['graphs', 'captions']:
            if sha256(raw[key+'_path']) != raw[key+'_sha256']:
                return {'status': 'INVALID', 'reason': f'raw_{key}_hash_mismatch'}
        if raw['captions_sha256'] != manifest['captions']['sha256']:
            return {'status': 'INVALID', 'reason': 'raw_caption_binding_disagrees'}
        if raw.get('decompressed_graphs_sha256') != manifest['graphs']['sha256']:
            return {'status': 'INVALID', 'reason': 'decompressed_graph_binding_disagrees'}
        review_binding = raw.get('source_review')
        if not review_binding:
            return {'status': 'PENDING', 'reason': 'approved_source_review_missing'}
        if sha256(review_binding['path']) != review_binding['sha256']:
            return {'status': 'INVALID', 'reason': 'source_review_hash_mismatch'}
        review = json.loads(Path(review_binding['path']).read_text())
        if not review.get('reviewed_at_utc') or review.get('fixture_only', False):
            return {'status': 'PENDING', 'reason': 'approved_source_review_incomplete'}
        if any(review.get(key+'_sha256') != raw[key+'_sha256'] for key in ['graphs', 'captions']):
            return {'status': 'INVALID', 'reason': 'approved_source_hashes_disagree'}
        method = review.get('review_method')
        if method == 'approved_source_link_and_download_hashes':
            if (review.get('status') != 'APPROVED_OFFICIAL_BRICKNET_SFT'
                    or not str(review.get('source_url', '')).startswith('https://')):
                return {'status': 'PENDING', 'reason': 'approved_source_review_incomplete'}
            provenance = 'approved_download_review'
        elif method == 'user_supplied_archive_and_member_hashes':
            if review.get('status') != 'ACCEPTED_USER_PROVIDED_BRICKNET_SFT':
                return {'status': 'PENDING', 'reason': 'archive_source_review_incomplete'}
            binding = review['archive_ingest']
            if sha256(binding['path']) != binding['sha256']:
                return {'status': 'INVALID', 'reason': 'archive_ingest_receipt_hash_mismatch'}
            ingest = json.loads(Path(binding['path']).read_text())
            if ingest.get('status') != 'USER_RELEASE_ARCHIVE_REGISTERED':
                return {'status': 'INVALID', 'reason': 'archive_ingest_not_registered'}
            for key, member in [('graphs', 'sft.npz.xz'), ('captions', 'captions_sft.jsonl.xz')]:
                observed = ingest['selected_members'][member]
                if observed['sha256'] != raw[key+'_sha256'] or observed['zip_member_crc'] != 'PASS':
                    return {'status': 'INVALID', 'reason': 'archive_member_binding_disagrees'}
            provenance = 'user_supplied_release_archive'
        else:
            return {'status': 'PENDING', 'reason': 'source_review_method_unsupported'}
        return {'status': 'PASS', 'reason': 'current_registered_files_and_review_bindings_verified',
                'graph_count': count, 'source_review_sha256': review_binding['sha256'],
                'provenance_kind': provenance,
                'publisher_authentication': 'NOT_INDEPENDENTLY_ESTABLISHED'}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {'status': 'INVALID', 'reason': 'registration_verification_error', 'details': str(exc)}

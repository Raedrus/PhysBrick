"""Freeze natural TRAIN extensions and fresh DEV targets before any policy runs."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import lzma
from pathlib import Path
import sys

from stage15_common import ROOT, connector, latest, read, sha
from prepare_stage15 import InventoryIndex, historical_sources
from collect_next_model_refinement import CORRECTED, PILOT, SPEC as REFINEMENT_SPEC
from future_options_discover import atomic_dump, state_profile
from pair_future_options import bind
from train_next_model_prototype import natural_episodes
from next_model_refinement_cases import RESOURCES
from e2brick_plus.backend import realize_graph
from e2brick_plus.completion import caption_clauses
from e2brick_plus.decisions import graph_payload, seat_once, subgraph
from e2brick_plus.future_experience import EpisodeIndex
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.interface_search import preserve_retained_edges
from e2brick_plus.next_model import realize_candidate
from e2brick_plus.prefix_program import source_order, target_program
from bricknet import load_catalog
from bricknet.graph import _graph_from_arrays
from bricknet.tree import ParseError
import numpy as np

SPEC = ROOT / 'experiments/next_model_v3/experience.json'
REFINEMENT = ROOT / 'outputs/next_model/refinement_20261118T050348Z'


def load_profile():
    return state_profile(PILOT, read(PILOT/'inputs/protocol.json'))


def receipt(graph, profile):
    return evaluate(graph, RESOURCES, profile)


def reference(parts, order, fork, profile):
    for pending in order[5:]:
        if not any(str(e['family']) == 'stud' and
                   {int(e['a']), int(e['b'])} == {pending, anchor}
                   for e in parts.edges for anchor in order[:4]):
            continue
        try:
            program = target_program(parts, [*order[:5], pending], 5, RESOURCES, maximum=1)
            candidate = realize_candidate(fork, program, 0, 4, RESOURCES)
        except (ParseError, ValueError, KeyError, IndexError, TypeError):
            continue
        if candidate.site is None or candidate.site[0] >= 4:
            continue
        if not np.allclose(candidate.endpoint.transforms[-1], parts.transforms[pending], atol=1e-4, rtol=0):
            continue
        child_port = None
        for edge in candidate.endpoint.edges:
            if str(edge['family']) != 'stud':
                continue
            a = int(edge['a']), int(edge['a_conn'])
            b = int(edge['b']), int(edge['b_conn'])
            if a == candidate.site and b[0] == 5:
                child_port = b[1]
            if b == candidate.site and a[0] == 5:
                child_port = a[1]
        if child_port is None:
            continue
        check = receipt(candidate.endpoint, profile)
        if check['status'] == 'PASS':
            return dict(reference_node=pending, part_id=int(parts.part_ids[pending]),
                        color=int(parts.colors[pending]), pose=parts.transforms[pending].tolist(),
                        site=list(candidate.site), child_port=child_port, program=program,
                        reference_check=check, endpoint=graph_payload(candidate.endpoint))
    return None


def choose_graph(row, arrays, catalog, profile, *, need_target):
    i = row['graph_index']
    ns, es = slice(*arrays['node_ptr'][i:i+2]), slice(*arrays['edge_ptr'][i:i+2])
    ids = arrays['part_ids'][ns]
    if not 6 <= len(ids) <= 32 or not all(int(p) in catalog for p in ids):
        return 'CATALOG_OR_SIZE', None
    graph = _graph_from_arrays(ids, arrays['colors'][ns], arrays['edge_kind'][es], arrays['edge_idx'][es],
                               arrays['edge_yaw'][es], arrays['edge_flip'][es], arrays['edge_rot'][es], None)
    try:
        _, transforms = realize_graph(graph)
        if transforms is None:
            return 'UNREALIZABLE_SOURCE', None
        graph, _ = seat_once(replace(graph, transforms=transforms), RESOURCES)
        order = source_order(graph, RESOURCES, 0)
        protected = subgraph(graph, order[:4])
        fork = preserve_retained_edges(protected, subgraph(graph, order[:5]))
        checks = [receipt(g, profile) for g in (protected, fork)]
        if any(c['status'] != 'PASS' for c in checks):
            return 'PREFIX_CHECK_NOT_PASS_' + '_'.join(c['status'] for c in checks), None
        target = reference(graph, order, fork, profile) if need_target else None
        if need_target and target is None:
            return 'NO_GROUNDED_EXACT_STUD_TARGET', None
    except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
        return 'GEOMETRY_ERROR_' + type(exc).__name__, None
    return 'ELIGIBLE', dict(graph_index=i, reference_order=order, inventory=ids.tolist(),
                            parent=graph_payload(protected), fork=graph_payload(fork),
                            qualification=checks, target=target)


def main(run):
    run.mkdir(parents=True, exist_ok=False)
    spec = read(SPEC)
    dataset = ROOT / 'data/manifests/sft_registration/registration.json'
    assets = latest('ASSETS')
    assets_train = assets / 'inputs/TRAIN_sources.json'
    assets_dev = assets / 'inputs/DEV_observed_cases.json'
    train_scaffolds = assets / 'inputs/scaffold_bank.json'
    assets_guard = read(assets / 'registered_manifest.json')['inputs']
    assert all(assets_guard[str(p.relative_to(assets))] == sha(p) for p in (assets_train,assets_dev,train_scaffolds))
    registration = read(dataset)
    paths = {k: Path(registration[k]['path']) for k in ('source_groups','graphs','captions')}
    assert all(sha(p) == registration[k]['sha256'] for k,p in paths.items())
    rows = [json.loads(line) for line in paths['source_groups'].read_text().splitlines()]
    by_id = {r['source_id']: r for r in rows}
    excluded, groups, _, _, history = historical_sources(ROOT, rows)
    stage16 = ROOT / 'outputs/stage16'
    plan = Path(read(stage16/'REVISED_PLAN_LATEST.json')['run_directory'])
    stage16_inputs = [plan/'inputs/main_origins.json', plan/'inputs/qualification_origins.json']
    for name in ('PILOT_LATEST','FOLLOWUP_LATEST'):
        stage16_inputs.append(Path(read(stage16/(name+'.json'))['run_directory'])/'inputs/cases.json')
    excluded_paths = [*stage16_inputs, assets_dev, PILOT/'inputs/train.json', PILOT/'inputs/dev.json']
    for path in excluded_paths:
        for value in read(path):
            case = value['case']
            excluded.add(case['source_id'])
            groups.add(case['group_id'])
    bank = list(natural_episodes().values())
    donor_inventory = InventoryIndex(r['inventory'] for r in bank)
    for ep in bank:
        groups.add(ep['group_id'])
        excluded.add(ep['source_id'])
    train_sources = read(assets_train)
    scaffold = [r for r in read(train_scaffolds) if r['split']=='TRAIN' and
                by_id[r['source_id']]['development_split']=='TRAIN']
    train_groups = {r['group_id'] for r in train_sources+scaffold}
    train_inventory = InventoryIndex(r['inventory'] for r in train_sources+bank)
    catalog_path = latest('CATALOG',8)/'catalog.json'
    catalog = {int(r['part_id']) for r in read(catalog_path)}
    with np.load(paths['graphs'], allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    for r in scaffold:
        i = by_id[r['source_id']]['graph_index']
        train_inventory.add(arrays['part_ids'][slice(*arrays['node_ptr'][i:i+2])])
        train_inventory.add(r['graph']['part_ids'])
    cohort, screening, population = {}, {}, {}
    profile = load_profile()
    key = lambda r: sha256(f"{spec['cohort_salt']}:{r['group_id']}".encode()).hexdigest()
    for split, limit in [('TRAIN',spec['extra_train_families']),('DEV',spec['dev_families'])]:
        panel = sorted((r for r in rows if r['development_split'] == split), key=key)
        cohort[split], screening[split] = [], []
        proposed = train_groups if split=='DEV' else set()
        overlap = train_inventory if split=='DEV' else donor_inventory
        population[split] = len(panel)
        for r in panel:
            sid, family, i = r['source_id'],r['group_id'],r['graph_index']
            if sid in excluded or family in groups or family in proposed:
                status, payload = 'PRIOR_OR_RESERVED_SOURCE_FAMILY',None
            elif overlap.near(arrays['part_ids'][slice(*arrays['node_ptr'][i:i+2])]):
                status, payload = 'INVENTORY_NEAR_REFERENCE_TRAIN' if split=='DEV' else 'INVENTORY_NEAR_DONOR',None
            else:
                status, payload = choose_graph(r, arrays, catalog, profile, need_target=split=='DEV')
            screening[split].append(dict(source_id=sid,group_id=family,status=status))
            if payload is None:
                continue
            payload['case'] = dict(id=f'operation_v3_{sid}', source_id=sid, group_id=family, split=split)
            cohort[split].append(payload)
            groups.add(family)
            if split=='TRAIN':
                train_inventory.add(payload['inventory'])
            if len(cohort[split])==limit:
                break
    selected = {5*v['graph_index']:v for values in cohort.values() for v in values}
    if selected:
        with lzma.open(paths['captions'], 'rt') as handle:
            for i, line in enumerate(handle):
                if i in selected:
                    caption = json.loads(line)['caption']
                    selected[i].update(caption=caption, clauses=caption_clauses(caption),
                                       caption_index=i)
                if i == max(selected):
                    break
    index = EpisodeIndex(bank, {v['case']['source_id']:v['inventory'] for v in selected.values()})
    from e2brick_plus.decisions import graph_from_payload
    from bricknet.tree import i2id
    for v in selected.values():
        target = v['target']
        v['release_caption'] = v['caption']
        if target:
            a, p = target['site']
            name = load_catalog().id_to_name[target['part_id']]
            v['caption'] += f' Keep the stud connector {p} of observed part {i2id(a)} clear for the later {name}.'
        choices = index.candidates(graph_from_payload(v['fork']),v,spec['checker_requests_per_arm']-1)
        if choices:
            head = choices[0][1]
            tail = next((record for _,record,_ in reversed(choices) if
                         record['group_id']!=head['group_id']),None)
        else:
            head,tail = None,None
        v['donors'] = dict(related=None if head is None else head['id'],
                           unrelated=None if tail is None else tail['id'],
                           rankings=[dict(id=ep['id'],source=ep['source_id'],group=ep['group_id'],score=float(score))
                                     for score,ep,_ in choices])
    atomic_dump(run/'COHORT.json', dict(cohort=cohort, screenings=screening, population=population,
        not_reached={s: population[s]-len(screening[s]) for s in population},
        exclusions={s: dict(Counter(v['status'] for v in screening[s])) for s in population},
        upstream_overlap='BrickNet pretraining exposure unknown; registered TRAIN/DEV family and deployed TRAIN data exclusions enforced'))
    checkpoints = [REFINEMENT/'decision.pt', *sorted(p for p in (REFINEMENT/'native').rglob('*') if p.is_file())]
    files = [SPEC, REFINEMENT_SPEC, dataset, *paths.values(), *excluded_paths, catalog_path, assets_train, train_scaffolds,
             *map(Path,history), CORRECTED/'CORRECTED_TRAIN_EPISODES.json', connector(), run/'COHORT.json',
             REFINEMENT/'COLLECTION_REGISTRATION.json',
             *sorted(REFINEMENT.glob('TRAIN_FORK_*.json')), *checkpoints,
             Path(__file__), ROOT/'scripts/run_operation_value.py', ROOT/'src/e2brick_plus/operation_value.py',
             ROOT/'src/e2brick_plus/next_model.py', ROOT/'scripts/operation_value_receipts.py',
             PILOT/'inputs/profile.json', PILOT/'inputs/catalog_masses.json', PILOT/'inputs/protocol.json',
             PILOT/'registered_manifest.json', ROOT/'data/models/WEIGHT_INTEGRITY_AUDIT.json']
    bind(run,'EXPERIMENT',files,
         dict(protocol=spec,counts={s:len(v) for s,v in cohort.items()},
              protected_evaluation_opened=False, dataset=registration['source_assertion']))
    print({s:[r['case']['source_id'] for r in values] for s,values in cohort.items()}, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

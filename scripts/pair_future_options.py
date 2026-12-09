#!/usr/bin/env python3
"""Execute matched TRAIN episode and same-state removal interventions."""
import argparse
from collections import Counter
from pathlib import Path
import sys

from stage15_common import ROOT, read, sha
from stage16_v4_contract import digest, retained
from future_options_discover import atomic_dump, config, decoding, state_profile


def bind(run, name, paths, extra):
    from datetime import datetime, timezone
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'command': [sys.executable, *sys.argv],
              'cwd': str(ROOT), 'bindings': {str(p): sha(p) for p in paths}, **extra}
    target = run / (name + '_REGISTRATION.json')
    if target.exists():
        previous = read(target)
        assert previous['bindings'] == record['bindings'], 'registered inputs or implementation changed'
    else:
        atomic_dump(target, record)


def episodes(run, cases, inventory):
    from bricknet.graph import _part_info
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.future_experience import state_features
    from e2brick_plus.interface_generation import exposed_ports

    result = []
    for row in cases:
        sid = row['case']['source_id']
        path = run / 'train' / (sid + '_discovery.json')
        raw = read(path)
        adds = [t for t in raw['operation_trace'] if t['operation'] == 'ADD'
                and t['status'] in {'PASS', 'FAIL'}]
        if not adds:
            continue
        # Chronological first checked real failure, otherwise checked first move.
        chosen = next((a for a in adds if a['status'] == 'FAIL'), adds[0])
        context = chosen['context']
        matching = []
        for event in raw.get('events', []):
            attempts = event['search_attempts'] + [p for r in event['recoveries'] for p in r['search_attempts']]
            matching.extend((a, b) for plan in attempts for pool in plan['pools']
                            for a in pool['event']['attempts'] for b in a['boundaries']
                            if b.get('check_id') == chosen['check_id'])
        assert len(matching) == 1
        attempt, boundary = matching[0]
        lines = attempt['text'].strip().splitlines()[:2 * boundary['parts']]
        protected = row['parent']
        parent = chosen['parent']
        retained(protected, parent)
        graph = graph_from_payload(parent)
        ports = [{'node': a, 'port': ac, 'kind': _part_info(graph.part_ids[a]).conns[ac][0],
                  'point_ldu': (graph.transforms[a] @ _part_info(graph.part_ids[a]).frames[ac])[:3, 3].tolist()}
                 for a, ac in exposed_ports(graph)]
        installed = next((c for c in raw['commit_records'] if chosen['check_id'] in c['check_ids']), None)
        value = (raw['final_quality']['balanced']-installed['quality_before']['balanced']
                 if installed is not None else None)
        result.append({'id': f"{sid}:{chosen['check_id']}", **row['case'],
                       'origin': 'NATURAL_TRAJECTORY', 'caption': row['caption'], 'clauses': row['clauses'],
                       'parent_digest': digest(parent), 'protected_digest': digest(protected),
                       'parent_graph': parent, 'available_ports': ports, 'mechanics': state_features(graph),
                       'support': 'released fixed world floor', 'gravity_m_s2': 9.81, 'extra_load_n': 0.,
                       'inventory': inventory[sid], 'program': '\n'.join(lines[-2:]) + '\nEND\n',
                       'candidate_program_prefix': '\n'.join(lines) + '\nEND\n',
                       'boundary_parts': boundary['parts'], 'synthetic_END': boundary['synthetic_END'],
                       'seed': context['seed'],
                       'observed_checker': {'status': chosen['status'], 'reason': chosen['receipt']['reason'],
                                            'version': chosen['receipt']['mechanics_profile']},
                       'observed_outcome': {'termination': raw['termination'] if installed is not None else 'UNVISITED',
                                            'proxy_change': value,
                                            'endpoint': raw.get('final_graph') if installed is not None else None},
                       'provenance': {'path': str(path), 'sha256': sha(path), 'check_id': chosen['check_id']}})
    return result


def observed(arm):
    return arm['termination'] not in {'BUDGET', 'UNQUALIFIED', 'NO_ORDINARY_OPTION', 'NO_ALTERNATIVE_SITE'}


def label(common, arm, epsilon):
    if not observed(common) or not observed(arm):
        return {'status': 'UNQUALIFIED_OR_CENSORED', 'gain': None}
    gain = arm['final_proxy']['balanced'] - common['final_proxy']['balanced']
    return {'status': 'TIE' if abs(gain) <= epsilon else 'PREFERRED' if gain > 0 else 'HARMFUL',
            'gain': gain}


def main(run, smoke=False, limit=None):
    import torch
    from e2brick_plus.completion import ClauseVisual
    from e2brick_plus.construction_budget import TrialVisual
    from e2brick_plus.decisions import graph_from_payload
    from e2brick_plus.future_construction import FutureConstruction, edit_features
    from e2brick_plus.future_experience import EpisodeIndex, EpisodeSampler
    from e2brick_plus.future_mechanics import evaluate
    from e2brick_plus.prefix_decoder import load_decoder
    from e2brick_plus.residual_decoder import ConstructionDecoder

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    p = read(run / 'inputs/protocol.json')
    registry = read(run / 'registered_manifest.json')
    train = read(run / 'inputs/train.json')
    inventories = {r['source_id']: r['inventory'] for r in read(Path(registry['assets']) / 'inputs/TRAIN_sources.json')}
    if smoke:
        qualifier = Path(read(ROOT / 'outputs/stage16/V4_STATUS.json')['qualification_run'])
        cases = [r for r in read(qualifier / 'inputs/cases.json') if r['case']['source_id'] == p['smoke_source']]
        results = run / 'smoke'
    else:
        cases, results = train, run / 'train'
    collection = [run / 'train' / (r['case']['source_id'] + '_discovery.json') for r in train]
    exact_paths = [Path(__file__), ROOT / 'scripts/future_options_discover.py',
                   *[ROOT / f'src/e2brick_plus/{name}.py' for name in
                     ('future_experience', 'future_construction', 'future_mechanics')],
                   run / 'registered_manifest.json', *collection]
    bind(run, 'SMOKE_PAIRED' if smoke else 'PAIRED', exact_paths,
         {'seed_blocks': p['seed_blocks'][:1] if smoke else p['seed_blocks'],
          'source_limit_per_invocation': limit, 'episode_count_limit': p['shortlist'],
          'edit_cut_arms_at_first_fork': [1, 2], 'qualification_fit_eligible': False,
          'episode_anchor': 'first committed installed endpoint, else qualified origin',
          'fork_order': 'first committed installed endpoint; forks without an observed ordinary addition censored'})
    memory = episodes(run, train, inventories)
    if not smoke:
        atomic_dump(run / 'TRAIN_EPISODES.json', memory)
    index = EpisodeIndex(memory, inventories)
    profile = state_profile(run, p)
    checker = lambda g: evaluate(g, ROOT / 'data/resources', profile)
    seeds = p['seed_blocks'][:1] if smoke else p['seed_blocks']
    cases = [row for row in cases if any(not (results / f"{row['case']['source_id']}_{seed}_paired.json").exists()
                                        for seed in seeds)]
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        return
    language, tok = load_decoder(ROOT, Path(registry['parent']))
    decoder = ConstructionDecoder(language, 'replay_lora')
    visual = ClauseVisual(ROOT, run, cases)
    cfg, generation = config(p), decoding(p)

    for row in cases:
        sid = row['case']['source_id']
        discovery = read(results / f'{sid}_discovery.json')
        if discovery['qualification']['status'] != 'PASS':
            continue
        protected = graph_from_payload(row['parent'])
        first_commits = discovery['commit_records']
        origin = graph_from_payload(first_commits[0]['endpoint']) if first_commits else protected
        retained(row['parent'], first_commits[0]['endpoint'] if first_commits else row['parent'])
        shortlist = index.candidates(origin, row, p['pilot_budget']-1)[:p['shortlist']]
        first, alternative = (shortlist[0], shortlist[1]) if len(shortlist) >= 2 else (None, None)

        def branch(seed, mode='none', episode=None, match=None, forced='auto', cut=1):
            sampler = EpisodeSampler(decoder, tok, generation, row, mode=mode, selected=episode, match=match)
            runner = FutureConstruction(ROOT, cfg, TrialVisual(visual), sampler=sampler, checker=checker)
            runner.reset(checks=p['pilot_budget'], wall=p['wall_seconds_per_arm'])
            return runner.construct_from(protected, origin, row, seed, forced=forced, cut=cut)

        for seed in seeds:
            path = results / f'{sid}_{seed}_paired.json'
            if path.exists():
                continue
            arms = {'none': branch(seed)}
            experience_rows, edit_rows = [], []
            if first is not None:
                arms['episode'] = branch(seed, 'forced', first[1], alternative[1])
                arms['alternative_episode'] = branch(seed, 'forced', alternative[1], first[1])
                paired_first = [arm['events'][0]['generation'][0]['generation'] if arm['events'] else {}
                                for arm in (arms['episode'], arms['alternative_episode'])]
                matched = (all(r.get('matching_prompt_length') for r in paired_first)
                           and paired_first[0]['prompt_tokens'] == paired_first[1]['prompt_tokens'])
                for key, choice in [('episode', first), ('alternative_episode', alternative)]:
                    row_label = label(arms['none'], arms[key], p['preference_epsilon'])
                    if not matched:
                        row_label = {'status': 'PROMPT_LENGTH_MISMATCH', 'gain': None}
                    experience_rows.append({'arm': key, 'episode_id': choice[1]['id'], 'features': choice[2],
                                            **row_label})
            grown = len(origin.part_ids)-len(protected.part_ids)
            if grown:
                arms['continue'] = branch(seed, forced='continue')
                arms['alternative_site'] = branch(seed, forced='alternative')
                for cut in range(1, min(grown, 2)+1):
                    arms[f'restore_{cut}'] = branch(seed, forced='restore', cut=cut)
                common = arms['continue']
                for key, arm in arms.items():
                    if key == 'alternative_site':
                        site = arm['commits'][0]['site'] if arm['commits'] else None
                        option = ('extend', site)
                    elif key.startswith('restore_'):
                        option = ('restore', int(key.rsplit('_', 1)[-1]))
                    elif key == 'continue':
                        option = ('extend', None)
                    else:
                        continue
                    row_label = label(common, arm, p['preference_epsilon'])
                    if row_label['gain'] is not None and common['events'][0]['ordinary_check_ids'] != arm['events'][0]['ordinary_check_ids']:
                        raise ValueError('first sampled checked continuation did not reproduce across arms')
                    edit_rows.append({'arm': key, 'option': option, **row_label,
                                      'features': edit_features(origin, option, p['pilot_budget']-1, grown, row['caption'])})
            atomic_dump(path, {'case': row['case'], 'fit_eligible': not smoke, 'seed': seed, 'caption': row['caption'],
                               'protected_sha256': digest(row['parent']), 'fork_sha256': digest(arms['none']['initial_graph']),
                               'registered_inventory_sha256': digest(inventories.get(sid, list(protected.part_ids))),
                               'arms': arms, 'experience_rows': experience_rows, 'edit_rows': edit_rows,
                               'fit_scope': 'frozen balanced clause proxy with verified endpoints'})
            print('PAIRED', sid, seed, grown, {key: a['termination'] for key, a in arms.items()},
                  [r['status'] for r in experience_rows], [r['status'] for r in edit_rows], flush=True)
    print('PAIRED_DONE', results, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    main(args.run.resolve(), args.smoke, args.limit)

"""Committed construction and TRAIN-only paired outcome correction.

Policies receive observed states and immediate checks. No target graph or future
branch is an argument to the controller. World transforms survive every commit.
"""
from collections import Counter, defaultdict
from itertools import combinations
import time

import numpy as np

from .dataset import graph_fingerprint
from .decisions import graph_payload, inventory_jaccard, subgraph
from .learning_data import solver_attempts_from_receipt


def observed_features(parent, action, checks, caption, horizon):
    observed = []
    for check in checks:
        receipt = check['receipt']
        physics = receipt.get('physics', {})
        observed.append({
            'status': check['status'], 'reason': check['reason'],
            'capacity_multiplier': physics.get('connector_load', {}).get('minimum_capacity_multiplier'),
            'parts': receipt.get('parts'), 'joints': receipt.get('joints'),
            'ground_contacts': receipt.get('ground_contacts'), 'body_contacts': receipt.get('body_contacts')})
    return {'caption': caption, 'observed_parent': graph_payload(parent),
            'candidate_endpoint': graph_payload(action['graph']),
            'retained_part_count': action['retained_part_count'], 'added_part_count': action['added_part_count'],
            'mode': action['mode'], 'mechanism': action['mechanism'],
            'caption_retrieval_score': action['caption_jaccard'],
            'observed_candidate_checks': observed, 'remaining_program_steps': horizon}


def signature(features):
    return features['mode'], features['mechanism']


class PairedOutcomeMemory:
    """Antisymmetric goal residuals between TRAIN alternatives, never DEV labels."""
    def __init__(self, records, config):
        self.records, self.config = records, config
        if any(row['split'] != 'TRAIN' for row in records):
            raise ValueError('paired memory must contain TRAIN outcomes only')

    @classmethod
    def build(cls, rows, predictions, config):
        if len(rows) != len(predictions):
            raise ValueError('prediction/row mismatch')
        grouped = defaultdict(list)
        for row, pred in zip(rows, predictions):
            p = row['provenance']
            if p['split'] != 'TRAIN':
                raise ValueError('cannot build memory from DEV outcomes')
            target = row['targets']['observed_terminal_visual_logit_gain']
            if target['mask']:
                grouped[(p['common_parent_sha256'], p['group_id'])].append((row, pred))
        records = []
        for (parent_hash, group), choices in sorted(grouped.items()):
            for (a, pa), (b, pb) in combinations(choices, 2):
                fa, fb = a['features'], b['features']
                delta = (a['targets']['observed_terminal_visual_logit_gain']['value']
                         - b['targets']['observed_terminal_visual_logit_gain']['value'])
                records.append({'split': 'TRAIN', 'group_id': group,
                    'source_id': a['provenance']['source_id'], 'common_parent_sha256': parent_hash,
                    'sample_ids': [a['sample_id'], b['sample_id']],
                    'parent_part_ids': fa['observed_parent']['part_ids'],
                    'signatures': [list(signature(fa)), list(signature(fb))],
                    'added_counts': [fa['added_part_count'], fb['added_part_count']],
                    'residual': float(delta - (pa[3]-pb[3]))})
        return cls(records, config)

    def corrections(self, features, query_group, caption_scores):
        n = len(features)
        total, used = np.zeros(n), []
        for i, j in combinations(range(n), 2):
            a, b = features[i], features[j]
            matches = []
            for index, row in enumerate(self.records):
                if row['group_id'] == query_group:
                    continue
                semantic = float(caption_scores.get(row['source_id'], -1))
                inventory = inventory_jaccard(a['observed_parent']['part_ids'], row['parent_part_ids'])
                if semantic < .35 or inventory < .25:
                    continue
                for direction, left, right in [(1., 0, 1), (-1., 1, 0)]:
                    if (list(signature(a)) != row['signatures'][left]
                            or list(signature(b)) != row['signatures'][right]):
                        continue
                    distance = (abs(a['added_part_count']-row['added_counts'][left])
                                + abs(b['added_part_count']-row['added_counts'][right]))
                    similarity = max(0., semantic)*inventory/(1+distance)
                    matches.append((similarity, index, direction))
            # A memory pair can match both orientations when signatures agree.
            # Use count distance to orient it; exact ties average, giving zero
            # for a pair that cannot be distinguished by observed descriptors.
            by_pair = defaultdict(list)
            for match in matches:
                by_pair[match[1]].append(match)
            collapsed = []
            for index, options in by_pair.items():
                best = max(x[0] for x in options)
                directions = [x[2] for x in options if abs(x[0]-best) < 1e-12]
                collapsed.append((best, index, float(np.mean(directions))))
            best = sorted(collapsed, key=lambda x: (-x[0], x[1]))[:self.config['nearest_pairs']]
            weight = sum(x[0] for x in best)
            if weight:
                delta = sum(w*d*float(np.clip(self.records[k]['residual'],
                    -self.config['residual_clip'], self.config['residual_clip'])) for w, k, d in best)/weight
                amount = self.config['correction_weight']*delta/max(1, n-1)
                total[i] += amount
                total[j] -= amount
                used.append({'candidates': [i, j], 'memory_pair_indices': [k for _, k, _ in best],
                             'pair_delta': float(delta), 'weighted_correction': float(amount)})
        return total, used


def run_committed(parent, caption, arm, case, config, propose, verifier, selector, *, clock=time.monotonic):
    """Run one controller; callback selectors see only physically checked actions."""
    started = clock()
    current = parent
    counts = {'checker_requests': 0, 'solver_attempts': 0, 'rollback_checker_requests': 0}
    costs = {'proposal_seconds': 0., 'checker_seconds': 0., 'selection_seconds': 0.}
    checks_by_status, reasons = Counter(), Counter()

    def check(graph, phase):
        tick = clock()
        receipt = verifier(graph)
        costs['checker_seconds'] += clock()-tick
        counts['checker_requests'] += 1
        counts['rollback_checker_requests'] += int(phase == 'rollback')
        solvers = solver_attempts_from_receipt(receipt)
        counts['solver_attempts'] += solvers
        checks_by_status[receipt['status']] += 1
        reasons[receipt['reason']] += 1
        return {'phase': phase, 'status': receipt['status'], 'reason': receipt['reason'],
                'graph_sha256': graph_fingerprint(graph), 'parts': len(graph.part_ids),
                'solver_attempts': solvers, 'receipt': receipt}

    initial = check(current, 'initial_parent')
    result = {'case': case, 'arm': arm, 'caption': caption, 'initial_parent': graph_payload(parent),
              'initial_parent_sha256': graph_fingerprint(parent), 'initial_check': initial, 'steps': []}
    seen = {graph_fingerprint(parent)}
    termination = 'DECISION_HORIZON_REACHED'
    if initial['status'] != 'PASS':
        termination = 'PARENT_NOT_QUALIFIED'
    else:
        for step in range(config['maximum_program_decisions']):
            if clock()-started >= config['per_trial_wall_seconds']:
                termination = 'WALL_BUDGET'
                break
            if counts['checker_requests'] >= config['maximum_checker_requests_per_trial']:
                termination = 'CHECKER_BUDGET'
                break
            tick = clock()
            actions = list(propose(current))
            costs['proposal_seconds'] += clock()-tick
            attempts, accepted, skipped_cycles = [], [], 0
            exhausted_budget = False
            for action in actions:
                endpoint = action['graph']
                if graph_fingerprint(endpoint) in seen:
                    skipped_cycles += 1
                    continue
                retained = action['retained_part_count']
                if not 0 < retained <= len(current.part_ids):
                    raise ValueError('invalid retained count')
                if (endpoint.part_ids[:retained] != current.part_ids[:retained]
                        or endpoint.colors[:retained] != current.colors[:retained]
                        or not np.allclose(endpoint.transforms[:retained], current.transforms[:retained], atol=1e-7, rtol=0)):
                    raise ValueError('action moved or replaced retained parts')
                if len(endpoint.part_ids) > config['maximum_state_parts']:
                    raise ValueError('action exceeds the registered model graph size')
                planned = len(current.part_ids)-retained + len(endpoint.part_ids)-retained
                if counts['checker_requests']+planned > config['maximum_checker_requests_per_trial']:
                    exhausted_budget = True
                    break
                observed = []
                for size in range(len(current.part_ids)-1, retained-1, -1):
                    observed.append(check(subgraph(current, range(size)), 'rollback'))
                    if observed[-1]['status'] != 'PASS':
                        break
                if not observed or observed[-1]['status'] == 'PASS':
                    for size in range(retained+1, len(endpoint.part_ids)+1):
                        observed.append(check(subgraph(endpoint, range(size)), 'add'))
                        if observed[-1]['status'] != 'PASS':
                            break
                status = observed[-1]['status'] if observed else 'UNKNOWN'
                record = {k: v for k, v in action.items() if k != 'graph'}
                record.update(candidate_index=len(attempts), endpoint=graph_payload(endpoint), checks=observed, status=status)
                attempts.append(record)
                if status == 'PASS':
                    features = observed_features(current, action, observed, caption, config['prediction_horizon_program_steps'])
                    accepted.append({'action': action, 'record': record, 'features': features})
                if len(accepted) >= config['accepted_candidate_cap_per_decision']:
                    break
                if clock()-started >= config['per_trial_wall_seconds']:
                    exhausted_budget = True
                    break
            event = {'step': step, 'parent_sha256': graph_fingerprint(current),
                     'proposed_actions': len(actions), 'skipped_committed_cycles': skipped_cycles,
                     'attempts': attempts, 'accepted_candidate_indices': [r['record']['candidate_index'] for r in accepted],
                     'chosen_candidate_index': None}
            if not accepted:
                termination = ('RESOURCE_BUDGET' if exhausted_budget else
                               'NO_ACCEPTED_PROPOSAL_WITH_UNKNOWN' if any(a['status'] == 'UNKNOWN' for a in attempts)
                               else 'NO_ACCEPTED_PROPOSAL')
                result['steps'].append(event)
                break
            tick = clock()
            choice, details = selector(current, accepted)
            costs['selection_seconds'] += clock()-tick
            if not 0 <= choice < len(accepted):
                raise ValueError('selector returned an invalid choice')
            chosen = accepted[choice]
            current = chosen['action']['graph']
            digest = graph_fingerprint(current)
            seen.add(digest)
            event.update(chosen_candidate_index=chosen['record']['candidate_index'], selection=details,
                         committed_endpoint_sha256=digest)
            result['steps'].append(event)
    result.update(termination=termination, status='PARENT_NOT_QUALIFIED' if termination == 'PARENT_NOT_QUALIFIED' else 'EXECUTED',
                  final_graph=graph_payload(current), final_sha256=graph_fingerprint(current),
                  committed_programs=sum(s['chosen_candidate_index'] is not None for s in result['steps']),
                  checks_by_status=dict(checks_by_status), check_reasons=dict(reasons),
                  costs=costs, wall_seconds=clock()-started, **counts)
    return result

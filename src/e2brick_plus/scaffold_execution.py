"""Stage9 committed execution with observed checker-feedback plan revision.

The Stage5-8 engine remains unchanged. Each retry consumes a decision and shares
all checker/wall budgets; rejected endpoints never become current state.
"""
import time
from collections import Counter
import numpy as np
from .dataset import graph_fingerprint
from .decisions import graph_payload, subgraph
from .learning_data import solver_attempts_from_receipt
from .closed_loop import observed_features

def run_committed(parent, caption, arm, case, config, propose, verifier, selector, *, clock=time.monotonic, feedback=None):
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
                # Checked failures can revise a planning hypothesis. They never
                # modify the assembly or bypass prefix acceptance.
                if (not exhausted_budget and feedback is not None
                        and step + 1 < config['maximum_program_decisions']
                        and counts['checker_requests'] < config['maximum_checker_requests_per_trial']
                        and clock()-started < config['per_trial_wall_seconds']
                        and feedback(current, attempts)):
                    event['recovery_requested'] = True
                    result['steps'].append(event)
                    continue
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

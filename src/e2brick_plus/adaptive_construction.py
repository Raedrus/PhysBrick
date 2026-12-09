"""Budgeted adaptive continuation with checked lookahead and suffix revision.

The sampler receives only the current graph, caption row, seed and chunk cap.
Every installed addition/removal has a PASS receipt from the same checker.
Stopping describes exhausted checked search, never semantic completion.
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from .dataset import graph_fingerprint
from .decisions import graph_payload, subgraph
from .interface_search import preserve_retained_edges
from .learning_data import solver_attempts_from_receipt
from .prefix_program import prompt, realize_program


DEFAULTS = {
    'samples_per_decision': 8, 'maximum_chunk_parts': 6,
    'maximum_state_parts': 48, 'maximum_decisions': 12,
    'maximum_checker_requests_per_trial': 384, 'per_trial_wall_seconds': 240,
    'search_depth': 3, 'search_beam': 2, 'proposal_retries': 2,
    'rollback_depths': [1, 2], 'accepted_cap': 8,
    'candidate_attempts_per_decision': 8, 'maximum_planning_pools': 5,
    'maximum_planning_checker_requests': 240,
    'recovery_reserved_checker_requests': 128,
}


def variable_chunk_prompt(graph, caption, scaffold=None, maximum=6):
    """Use native syntax, disclosing grouped text for dense observed contacts.

    Above 64 edges only the textual LINK representation changes. The supplied
    graph, relational encoder, native realizer and physical checker retain all
    individual engagements. Nodes, poses, caption and scaffold stay complete.
    """
    if not isinstance(maximum, int) or maximum < 1:
        raise ValueError('maximum must be a positive integer')
    if graph is not None and len(graph.edges) > 64:
        # Avoid materializing thousands of redundant LINK rows. This shallow
        # dataclass copy affects only prompt serialization, never policy state.
        original = prompt(replace(graph, edges=graph.edges[:0]), caption, scaffold)
        groups = Counter((int(e['a']), int(e['b']), str(e['family'])) for e in graph.edges)
        links = ['LINK_ENCODING GROUPED_COUNTS. Individual engagements are retained in full geometry state; text shows node-pair/family counts.']
        links += [f'LINK_GROUP {a} {b} {family} {count}' for (a, b, family), count in sorted(groups.items())]
        observed, scaffold_text = original.rsplit('\nSCAFFOLD\n', 1)
        original = observed + '\n' + '\n'.join(links) + '\nSCAFFOLD\n' + scaffold_text
    else:
        original = prompt(graph, caption, scaffold)
    _, rest = original.split('\n', 1)
    count = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}.get(maximum, str(maximum))
    return f'Continue a LEGO assembly. Generate up to {count} new native node/connection pairs.\n' + rest


def pair_boundaries(text, maximum):
    """Yield explicit prefixes; a synthesized END never becomes a model END.

    Native node/connection parsing is deliberately left to realize_program.
    An unfinished trailing node or a later END does not erase earlier pairs.
    """
    lines = text.strip().splitlines()
    if lines == ['STOP']:
        return []
    result = []
    for parts in range(1, maximum + 1):
        end = 2 * parts
        if end > len(lines) or any(line in ('STOP', 'END') for line in lines[:end]):
            break
        native_end = len(lines) > end and lines[end] == 'END'
        result.append({
            'text': '\n'.join(lines[:end]) + '\nEND\n', 'parts': parts,
            'kind': 'NATIVE_END' if native_end else 'COMPLETE_PAIR_PREFIX_EXTRACTION',
            'native_END_at_boundary': native_end,
            'synthetic_END': not native_end,
            'original_sample_fully_consumed': native_end and len(lines) == end + 1,
            'consumed_sample_lines': end + int(native_end),
            'original_sample_lines': len(lines),
            'original_program_intention': 'UNKNOWN',
        })
        if native_end:
            break
    return result


def diversified_plan_indices(candidates, seed, beam=2):
    """Keep the best endpoint and favor an independently sampled root path."""
    if not candidates:
        return []
    best = int(np.argmax([p['score'] for p in candidates]))
    result = [best]
    rng = np.random.default_rng(seed)
    while len(result) < min(beam, len(candidates)):
        others = [i for i in range(len(candidates)) if i not in result]
        used_roots = {candidates[i]['actions'][0]['sample_index'] for i in result}
        diverse = [i for i in others if candidates[i]['actions'][0]['sample_index'] not in used_roots]
        result.append(int(rng.choice(diverse or others)))
    return result


class AdaptiveConstruction:
    """Sampler callback: sampler(graph, row, seed, max_chunk) -> (samples, meta).

    Each sample is a mapping with ``text`` and optionally ``tokens``. The
    callback owns decoding/conditioning; it cannot bypass native realization
    or physical checking. ``visual.score(graph, source_id)`` supplies balanced
    endpoint quality. A supplied checker has signature checker(graph)->receipt.
    """

    def __init__(self, root, cfg, visual, profile=None, *, sampler, checker=None):
        self.root = Path(root)
        self.cfg = dict(DEFAULTS, **cfg)
        self.visual, self.profile = visual, profile
        self.sampler, self.checker = sampler, checker
        if self.cfg['search_depth'] not in (1, 2, 3):
            raise ValueError('search_depth must be 1, 2, or 3')
        for name in ('maximum_chunk_parts', 'maximum_state_parts', 'search_beam',
                     'candidate_attempts_per_decision', 'accepted_cap',
                     'maximum_planning_pools', 'maximum_planning_checker_requests'):
            if self.cfg[name] < 1:
                raise ValueError(f'{name} must be positive')
        if self.cfg['proposal_retries'] < 0:
            raise ValueError('proposal_retries must be nonnegative')
        if self.cfg['recovery_reserved_checker_requests'] < 0:
            raise ValueError('recovery_reserved_checker_requests must be nonnegative')
        if any(n not in (1, 2) for n in self.cfg['rollback_depths']):
            raise ValueError('rollback_depths supports one or two generated parts')
        self.reset(self.cfg['maximum_checker_requests_per_trial'], self.cfg['per_trial_wall_seconds'])

    def reset(self, checks=None, wall=None):
        self.counts = Counter()
        self.operation_trace = []
        self.records = []
        self.started = time.monotonic()
        self.max_checks = self.cfg['maximum_checker_requests_per_trial'] if checks is None else checks
        self.wall = self.cfg['per_trial_wall_seconds'] if wall is None else wall
        self.protected = None
        self._plan_check_limit = None

    def available(self):
        return self.counts['checker_requests'] < self.max_checks and time.monotonic() - self.started < self.wall

    def _planning_available(self):
        return self.available() and (self._plan_check_limit is None or self.counts['checker_requests'] < self._plan_check_limit)

    def _assert_retained(self, parent, endpoint):
        n = len(parent.part_ids)
        if len(endpoint.part_ids) < n:
            raise AssertionError('retained parts removed')
        if endpoint.part_ids[:n] != parent.part_ids or endpoint.colors[:n] != parent.colors:
            raise AssertionError('retained identities/colors changed')
        if not np.array_equal(endpoint.transforms[:n], parent.transforms):
            raise AssertionError('retained world poses changed')
        if endpoint.edges[:len(parent.edges)].tobytes() != parent.edges.tobytes():
            raise AssertionError('retained edge rows changed')

    def _check(self, graph, kind, *, parent=None, context=None):
        if not self.available():
            return None
        if self.protected is not None:
            self._assert_retained(self.protected, graph)
        started = time.monotonic()
        if self.checker is None:
            from .articulated_physics import evaluate_articulated_assembly
            receipt = evaluate_articulated_assembly(graph, self.root / 'data/resources', self.profile)
        else:
            receipt = self.checker(graph)
        receipt = dict(receipt)
        receipt.pop('body_properties', None)
        self.counts['checker_seconds'] += time.monotonic() - started
        self.counts['checker_requests'] += 1
        self.counts['solver_attempts'] += solver_attempts_from_receipt(receipt)
        self.counts[receipt['status']] += 1
        trace = {
            'check_id': len(self.operation_trace), 'operation': kind,
            'parent': None if parent is None else graph_payload(parent),
            'endpoint': graph_payload(graph), 'receipt': receipt,
            'status': receipt['status'], 'installed': False, 'context': context,
            'checker_request': self.counts['checker_requests'],
        }
        self.operation_trace.append(trace)
        return trace

    def _score(self, graph, row):
        quality = self.visual.score(graph, row['case']['source_id'])
        if not np.isfinite(quality['balanced']):
            raise ValueError('nonfinite balanced score')
        return quality

    def accepted(self, graph, row, seed):
        """Check sampled paths incrementally once, retaining each PASS boundary."""
        event = {'parent': graph_payload(graph), 'seed': int(seed), 'attempts': [],
                 'generation': {}, 'censored': False, 'planning_cap_reached': False}
        max_chunk = min(self.cfg['maximum_chunk_parts'], self.cfg['maximum_state_parts'] - len(graph.part_ids))
        if max_chunk <= 0:
            event['state_cap'] = True
            return [], event
        if not self._planning_available():
            event['censored'] = not self.available()
            event['planning_cap_reached'] = self.available()
            return [], event
        tick = time.monotonic()
        samples, metadata = self.sampler(graph, row, int(seed), max_chunk)
        metadata = dict(metadata)
        metadata['samples'] = samples
        event['generation'] = metadata
        self.counts['sampler_requests'] += 1
        self.counts['generation_seconds'] += metadata.get('seconds', time.monotonic() - tick)
        self.counts['generation_tokens'] += metadata.get('generated_tokens', sum(s.get('tokens', 0) if isinstance(s.get('tokens', 0), (int, float)) else len(s['tokens']) for s in samples))
        actions, seen, accepted_paths = [], set(), 0
        for sample_index, sample in enumerate(samples[:self.cfg['candidate_attempts_per_decision']]):
            if accepted_paths >= self.cfg['accepted_cap']:
                break
            text = sample['text']
            attempt = {'sample_index': sample_index, 'text': text, 'boundaries': [], 'checks': [], 'status': 'NO_COMPLETE_PAIR'}
            event['attempts'].append(attempt)
            previous, check_ids, checks = graph, [], []
            path_had_action = False
            if text.strip() == 'STOP':
                attempt['status'] = 'NATIVE_STOP_SAMPLE'
                continue
            for boundary in pair_boundaries(text, max_chunk):
                if not self._planning_available():
                    event['censored'] = not self.available()
                    event['planning_cap_reached'] = self.available()
                    break
                record = {k: v for k, v in boundary.items() if k != 'text'}
                attempt['boundaries'].append(record)
                try:
                    endpoint, parse_receipt = realize_program(
                        graph, boundary['text'], self.root / 'data/resources',
                        maximum=self.cfg['maximum_chunk_parts'], max_parts=self.cfg['maximum_state_parts'])
                    if endpoint is None:
                        raise ValueError('pair extraction produced STOP')
                    # Restore all already checked rows, including generated ones.
                    endpoint = preserve_retained_edges(previous, endpoint)
                    self._assert_retained(previous, endpoint)
                    if len(endpoint.part_ids) != len(previous.part_ids) + 1:
                        raise ValueError('boundary did not add exactly one part')
                    record['parse_receipt'] = parse_receipt
                except Exception as exc:
                    record.update(status='PARSE_ERROR', error=str(exc))
                    attempt['status'] = 'PARSE_ERROR'
                    break
                checked = self._check(endpoint, 'ADD', parent=previous,
                                      context={'seed': int(seed), 'sample_index': sample_index, 'boundary_parts': boundary['parts']})
                if checked is None:
                    event['censored'] = True
                    break
                checks.append(checked['receipt'])
                check_ids.append(checked['check_id'])
                attempt['checks'].append(checked['receipt'])
                record.update(status=checked['status'], check_id=checked['check_id'])
                attempt['status'] = checked['status']
                if checked['status'] != 'PASS':
                    break
                previous = endpoint
                digest = graph_fingerprint(endpoint)
                if digest in seen:
                    record['duplicate'] = True
                    continue
                seen.add(digest)
                quality = self._score(endpoint, row)
                record['quality'] = quality
                checked['quality_after'] = quality
                action = {
                    'graph': endpoint, 'quality': quality, 'text': boundary['text'],
                    'sample_index': sample_index, 'attempt_index': len(event['attempts']) - 1,
                    'boundary_receipt': dict(record), 'checks': list(checks),
                    'check_ids': list(check_ids), 'status': 'PASS',
                }
                actions.append(action)
                path_had_action = True
            if path_had_action:
                accepted_paths += 1
            if event['censored'] or event['planning_cap_reached']:
                break
        event['accepted_sample_paths'] = accepted_paths
        event['accepted_boundary_actions'] = len(actions)
        return actions, event

    def plan(self, graph, row, seed, remaining=None, comparison_score=None, *, check_limit=None):
        """Globally bounded beam over complete, incrementally checked chunks."""
        baseline = self._score(graph, row)['balanced'] if comparison_score is None else comparison_score
        depth = min(self.cfg['search_depth'], self.cfg['maximum_decisions'] if remaining is None else remaining)
        event = {'parent': graph_payload(graph), 'STOP_score': baseline, 'pools': [],
                 'plans': [], 'chosen_path': None, 'censored': False}
        plans, frontier = [], [{'actions': [], 'graph': graph}]
        start_checks = self.counts['checker_requests']
        self._plan_check_limit = min(start_checks + self.cfg['maximum_planning_checker_requests'],
                                     self.max_checks if check_limit is None else check_limit)
        event['checker_allocation_limit'] = self._plan_check_limit
        try:
            for level in range(depth):
                candidates = []
                for branch_index, branch in enumerate(frontier):
                    if len(event['pools']) >= self.cfg['maximum_planning_pools'] or not self._planning_available():
                        event['planning_cap_reached'] = self.available()
                        event['censored'] = not self.available()
                        break
                    pool_seed = int(seed + level * 1009 + branch_index * 101)
                    accepted, pool = self.accepted(branch['graph'], row, pool_seed)
                    event['pools'].append({'depth': level + 1, 'branch': branch_index, 'event': pool})
                    event['censored'] |= pool['censored']
                    for action in accepted:
                        path = branch['actions'] + [action]
                        candidate = {'actions': path, 'graph': action['graph'], 'score': action['quality']['balanced']}
                        plans.append(candidate)
                        candidates.append(candidate)
                    if pool['planning_cap_reached']:
                        event['planning_cap_reached'] = True
                if not candidates or event['censored'] or event.get('planning_cap_reached'):
                    break
                # Best endpoint plus a seeded alternative, across the whole level.
                indices = diversified_plan_indices(candidates, seed + level * 10007, self.cfg['search_beam'])
                frontier = [candidates[i] for i in indices]
        finally:
            self._plan_check_limit = None
        event['plans'] = [self._plan_receipt(p) for p in plans]
        event['checked_plan_count'] = len(plans)
        event['checker_requests'] = self.counts['checker_requests'] - start_checks
        improving = [plan for plan in plans if plan['score'] > baseline]
        chosen = max(improving, key=lambda plan: self._plan_priority(plan, row), default=None)
        if chosen is not None:
            event['chosen_path'] = self._plan_receipt(chosen)
        return chosen, event

    def _plan_priority(self, plan, row):
        return plan['score']

    @staticmethod
    def _plan_receipt(plan):
        return {'score': plan['score'], 'chunks': len(plan['actions']),
                'endpoint': graph_payload(plan['graph']),
                'actions': [{'sample_index': a['sample_index'], 'boundary_parts': a['boundary_receipt']['parts'],
                             'check_ids': a['check_ids'], 'score': a['quality']['balanced'],
                             'boundary_receipt': a['boundary_receipt']} for a in plan['actions']]}

    def _retry_plans(self, graph, row, seed, remaining, baseline, event, *, check_limit=None):
        chosen = None
        for retry in range(self.cfg['proposal_retries'] + 1):
            if not self.available() or (check_limit is not None and self.counts['checker_requests'] >= check_limit):
                event['allocation_exhausted'] = self.available()
                break
            chosen, attempt = self.plan(graph, row, seed + retry * 100003, remaining, baseline, check_limit=check_limit)
            attempt['retry'] = retry
            event['search_attempts'].append(attempt)
            if chosen is not None:
                return chosen
        return chosen

    def _recovery(self, current, row, seed, remaining, baseline, event):
        # Every reduction is checked before the sampler sees that reduced state.
        reduced, removals = current, []
        generated = len(current.part_ids) - len(self.protected.part_ids)
        depths = sorted(set(n for n in self.cfg['rollback_depths'] if n <= generated))
        if not depths:
            return None, []
        for removed in range(1, max(depths) + 1):
            if len(reduced.part_ids) <= len(self.protected.part_ids) or not self.available():
                break
            if removed == 1 or removed - 1 in depths:
                remaining_modes = sum(n >= removed for n in depths)
                remaining_checks = self.max_checks - self.counts['checker_requests']
                # Each feasible checked reduction receives a share, including
                # its removal checks. Earlier retries cannot spend later shares.
                mode_limit = self.counts['checker_requests'] + remaining_checks // remaining_modes
            if self.counts['checker_requests'] >= mode_limit:
                break
            candidate = subgraph(reduced, range(len(reduced.part_ids) - 1))
            self._assert_retained(self.protected, candidate)
            checked = self._check(candidate, 'REMOVE_GENERATED_SUFFIX', parent=reduced,
                                  context={'seed': int(seed), 'removed_generated_parts': removed})
            if checked is None:
                break
            recovery = {'removed_generated_parts': removed, 'check_id': checked['check_id'],
                        'status': checked['status'], 'reduced_graph': graph_payload(candidate), 'search_attempts': [],
                        'checker_allocation_limit': mode_limit}
            event['recoveries'].append(recovery)
            if checked['status'] != 'PASS':
                break
            removals.append(checked['check_id'])
            reduced = candidate
            if removed not in depths:
                continue
            chosen = self._retry_plans(reduced, row, seed + removed * 1000003, remaining, baseline, recovery,
                                       check_limit=mode_limit)
            if chosen is not None:
                return chosen, list(removals)
        return None, []

    def construct(self, graph, row, seed, decisions=None, *, reset=False):
        """Qualify input once; retry/revise search before a bounded stopping reason."""
        if reset:
            self.reset()
        self.protected = graph
        protected_digest = graph_fingerprint(graph)
        initial = self._score(graph, row)
        current, events, commits = graph, [], []
        initial_check = self._check(graph, 'INITIAL_QUALIFICATION')
        termination = 'BUDGET' if initial_check is None else 'PARENT_NOT_QUALIFIED'
        maximum = self.cfg['maximum_decisions'] if decisions is None else min(decisions, self.cfg['maximum_decisions'])
        if initial_check is not None and initial_check['status'] == 'PASS':
            initial_check['installed'] = True
            termination = 'HORIZON'
            while len(commits) < maximum:
                if not self.available():
                    termination = 'BUDGET'
                    break
                if len(current.part_ids) >= self.cfg['maximum_state_parts']:
                    # A full state may still be revised by checked suffix recovery.
                    state_cap = True
                else:
                    state_cap = False
                baseline = self._score(current, row)['balanced']
                event = {'decision': len(events), 'parent': graph_payload(current), 'STOP_score': baseline,
                         'search_attempts': [], 'recoveries': [], 'chosen_plan': None, 'state_cap': state_cap}
                events.append(event)
                generated = len(current.part_ids) - len(self.protected.part_ids)
                feasible_depths = sorted(set(n for n in self.cfg['rollback_depths'] if n <= generated))
                remaining_checks = self.max_checks - self.counts['checker_requests']
                reserve = (min(self.cfg['recovery_reserved_checker_requests'],
                               max(0, remaining_checks - max(1, remaining_checks // (1 + len(feasible_depths)))))
                           if feasible_depths else 0)
                normal_limit = self.max_checks - reserve
                event['checker_allocation'] = {'remaining_before_search': remaining_checks,
                    'ordinary_search_limit': normal_limit, 'reserved_for_recovery': reserve,
                    'feasible_rollback_depths': feasible_depths,
                    'policy': 'ordinary_ceiling_then_equal_remaining_shares_per_reduced_state'}
                plan = self._retry_plans(current, row, int(seed + len(events) * 10000019), maximum - len(commits), baseline, event,
                                         check_limit=normal_limit)
                removal_ids = []
                if plan is None and self.available():
                    plan, removal_ids = self._recovery(current, row, int(seed + len(events) * 100000007),
                                                      maximum - len(commits), baseline, event)
                if plan is None:
                    attempts = event['search_attempts'] + [p for r in event['recoveries'] for p in r['search_attempts']]
                    observed = any(p['checked_plan_count'] for p in attempts)
                    termination = ('BUDGET' if not self.available() else
                                   'NO_IMPROVING_CHECKED_PLAN' if observed else 'NO_CHECKED_CONTINUATION')
                    event['termination'] = termination
                    break
                event['chosen_plan'] = dict(self._plan_receipt(plan),
                    removal_check_ids=removal_ids, comparison_score=baseline,
                    checked_terminal_gain=plan['score'] - baseline)
                for check_id in removal_ids:
                    trace = self.operation_trace[check_id]
                    assert trace['status'] == 'PASS'
                    trace['installed'] = True
                    # Use the exact already checked graph, not a reconstructed pose.
                    current = subgraph(current, range(len(current.part_ids) - 1))
                    assert graph_payload(current) == trace['endpoint']
                for action in plan['actions']:
                    self._assert_retained(current, action['graph'])
                    before = self._score(current, row)
                    for check_id in action['check_ids']:
                        trace = self.operation_trace[check_id]
                        assert trace['status'] == 'PASS'
                        trace['installed'] = True
                    commits.append({'parent': graph_payload(current), 'endpoint': graph_payload(action['graph']),
                                    'text': action['text'], 'quality_before': before, 'quality_after': action['quality'],
                                    'immediate_dip': action['quality']['balanced'] < before['balanced'],
                                    'checked_in_plan': True, 'check_ids': action['check_ids'],
                                    'boundary_receipt': action['boundary_receipt'], 'decision': len(events) - 1,
                                    'plan_endpoint_score': plan['score'], 'plan_comparison_score': baseline,
                                    'plan_terminal_gain': plan['score'] - baseline})
                    current = action['graph']
                    self._assert_retained(graph, current)
        self.records = events
        return {'initial_graph': graph_payload(graph), 'initial_quality': initial,
                'final_graph': graph_payload(current), 'final_quality': self._score(current, row),
                'protected_prefix_parts': len(graph.part_ids), 'protected_prefix_sha256': protected_digest,
                'initial_check': None if initial_check is None else initial_check['receipt'],
                'events': events, 'decisions': events, 'commit_records': commits, 'commits': len(commits),
                'termination': termination, 'semantic_completion': 'NOT_ASSESSED',
                'operation_trace': self.operation_trace, 'counts': dict(self.counts),
                'elapsed_seconds': time.monotonic() - self.started}

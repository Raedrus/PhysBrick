"""Checked native construction with measured interventions on the generated suffix."""
import time

import numpy as np
from bricknet.core import Part
from bricknet.tree import parse_edge, parse_node
import bricknet

from .adaptive_construction import AdaptiveConstruction, pair_boundaries
from .construction_budget import ColdVisualBudgetMixin
from .dataset import graph_fingerprint
from .decisions import graph_payload, subgraph
from .future_experience import FAMILIES, state_features
from .interface_generation import exposed_ports


def first_site(graph, program):
    from bricknet.graph import _EDGE_DT, _tree_edge_row
    lines = program.strip().splitlines()
    if len(lines) < 2 or lines[1].startswith('GROUND '):
        return None
    catalog = bricknet.load_catalog()
    parts = [Part(pid, color) for pid, color in zip(graph.part_ids, graph.colors)]
    node = lines[0]
    if ' | code:' in node:
        left, _ = node.rsplit(' | code:', 1)
        node = left + ' | ' + next(iter(catalog.color_to_code))
    pid = parse_node(node, catalog).part_id
    edge = parse_edge(lines[1], parts, pid, catalog)
    row = np.asarray([_tree_edge_row(edge, edge.parent, len(parts), parts[edge.parent].part_id, pid)], dtype=_EDGE_DT)[0]
    port = row['a_conn'] if row['a'] == edge.parent else row['b_conn']
    return (int(edge.parent), int(port))


def edit_features(graph, option, budget, generated, caption):
    from bricknet.graph import _part_info
    kind, value = option
    site = [0.] * 9
    if kind == 'extend' and value is not None:
        n, p = value
        info = _part_info(graph.part_ids[n])
        frame = graph.transforms[n] @ info.frames[p]
        site = [1., *[float(info.conns[p][0] == k) for k in FAMILIES], *(frame[:3, 3]*.0004)]
    goal = caption.lower()
    relations = [float(term in goal) for term in ('support', 'top', 'base', 'side', 'hinge',
                                                  'arm', 'handle', 'wheel', 'red', 'black')]
    return [*state_features(graph), float(kind == 'restore'),
            (value/44 if kind == 'restore' else 0.), generated/44, min(budget, 384)/384,
            *site, *relations]


class FutureConstruction(ColdVisualBudgetMixin, AdaptiveConstruction):
    def __init__(self, *args, edit=None, proactive=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.edit, self.proactive = edit, proactive

    def _check(self, graph, kind, *, parent=None, context=None):
        trace = super()._check(graph, kind, parent=parent, context=context)
        if trace is not None:
            receipt = trace['receipt']
            physics = receipt.get('physics', {})
            if 'solver_calls' in physics:
                self.counts['solver_attempts'] += physics['solver_calls']
        return trace

    def actions(self, graph, row, seed, site=None, limit=None):
        self.sampler.remaining = self.max_checks-self.counts['checker_requests']
        original = self.sampler

        def filter_samples(original_graph, original_row, original_seed, max_chunk):
            original.site = site
            try:
                samples, meta = original(original_graph, original_row, original_seed, max_chunk)
            finally:
                original.site = None
            self.counts['prompt_tokens'] += meta.get('prompt_tokens', 0) * self.cfg['candidate_attempts_per_decision']
            self.counts['retrieval_seconds'] += meta.get('state_preparation_seconds', 0.)
            if site is None:
                return samples, meta
            selected = []
            for sample in samples:
                try:
                    if pair_boundaries(sample['text'], 1) and first_site(graph, sample['text']) == site:
                        selected.append(sample)
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    continue
            meta.update(pre_filter_samples=samples, required_site=list(site))
            return selected, meta

        self.sampler = filter_samples
        self._plan_check_limit = limit
        try:
            actions, record = self.accepted(graph, row, seed)
        finally:
            self.sampler = original
            self._plan_check_limit = None
        actions.sort(key=lambda action: (-action['quality']['balanced'], action['sample_index'],
                                         action['boundary_receipt']['parts']))
        return actions, record

    def remove(self, graph, depth, limit):
        candidate, removed = graph, []
        for _ in range(depth):
            if self.counts['checker_requests'] >= limit or len(candidate.part_ids) <= len(self.protected.part_ids):
                return None, removed
            reduced = subgraph(candidate, range(len(candidate.part_ids) - 1))
            self._assert_retained(reduced, candidate)
            checked = self._check(reduced, 'REMOVE_GENERATED_SUFFIX', parent=candidate)
            if checked is None or checked['status'] != 'PASS':
                return None, removed
            removed.append(checked['check_id'])
            candidate = reduced
        return candidate, removed

    def install(self, current, base, action, removals, row, commits):
        self._assert_retained(self.protected, base)
        self._assert_retained(base, action['graph'])
        cursor = graph_payload(current)
        for index in removals + action['check_ids']:
            trace = self.operation_trace[index]
            if trace['status'] != 'PASS' or trace['parent'] != cursor:
                raise ValueError('commit differs from checked lineage')
            cursor = trace['endpoint']
        if cursor != graph_payload(action['graph']):
            raise ValueError('commit endpoint differs from checked realization')
        for index in removals + action['check_ids']:
            self.operation_trace[index]['installed'] = True
        commits.append({'parent': graph_payload(current), 'generation_parent': graph_payload(base),
                        'endpoint': cursor, 'program': action['text'], 'quality': action['quality'],
                        'prompt': action.get('prompt'), 'check_ids': action['check_ids'],
                        'synthetic_END': action['boundary_receipt']['synthetic_END'],
                        'removal_check_ids': removals, 'site': first_site(base, action['text'])})
        return action['graph']

    def choose(self, graph, row, remaining):
        generated = len(graph.part_ids)-len(self.protected.part_ids)
        possible = [('extend', None)]
        possible.extend(('extend', site) for site in exposed_ports(graph))
        possible.extend(('restore', depth) for depth in range(1, min(generated, remaining-1) + 1))
        if self.edit is None:
            return ('restore', 1) if self.proactive and generated and remaining > 1 else ('extend', None), []
        x = [edit_features(graph, option, remaining, generated, row['caption']) for option in possible]
        scores = self.edit(x)
        ranking = list(zip(possible, map(float, scores)))
        best = int(np.argmax(scores))
        return possible[best] if scores[best] > 0 else possible[0], ranking

    def construct_from(self, protected, start, row, seed, *, forced='auto', cut=1):
        """Start from a common installed fork. Commit only complete checked transactions."""
        self.protected = protected
        self._assert_retained(protected, start)
        self.start_visual_budget(self.visual, 0)
        initial = self._check(start, 'INITIAL_QUALIFICATION')
        self.initial = initial
        if initial is None or initial['status'] != 'PASS':
            return self.finish(start, start, row, [], [], 'UNQUALIFIED')
        initial['installed'] = True
        current, events, commits = start, [], []
        termination = 'HORIZON'
        for decision in range(self.cfg['maximum_decisions']):
            if not self.available():
                termination = 'BUDGET'
                break
            base = current
            before = self._score(current, row)['balanced']
            event = {'parent': graph_payload(current), 'generation': [], 'seed': seed+1009*decision,
                     'starting_checks': self.counts['checker_requests'], 'proxy_before': before}
            events.append(event)
            start_force = forced if decision == 0 else 'auto'
            remaining = self.max_checks-self.counts['checker_requests']
            requests = event['starting_checks']
            max_cut = len(current.part_ids)-len(protected.part_ids)
            reserve = min(self.cfg['recovery_reserved_checker_requests'], max(0, remaining//3)) if max_cut else 0
            limit = self.max_checks-reserve
            site = None
            if start_force == 'auto':
                option, ranking = self.choose(current, row, remaining)
                event['edit_predictions'] = ranking
                if option[0] == 'extend':
                    site = option[1]
            else:
                option = ('restore', cut) if start_force == 'restore' else ('extend', None)
            event['selected_operation'] = option
            # First sample the ordinary branch on every restoration fork.
            actions, pool = self.actions(current, row, event['seed'], site=site, limit=limit)
            event['generation'].append(pool)
            if not actions and site is not None and self.available():
                actions, pool = self.actions(current, row, event['seed'], limit=limit)
                event['generation'].append(pool)
            ordinary = actions[0] if actions else None
            event['ordinary_admissible'] = ordinary is not None
            event['ordinary_check_ids'] = ordinary['check_ids'] if ordinary else []
            event['ordinary_site'] = first_site(current, ordinary['text']) if ordinary else None
            event['ordinary_admissible_options'] = [
                {'site': first_site(current, a['text']), 'checks': a['check_ids'],
                 'digest': graph_fingerprint(a['graph'])} for a in actions
            ]
            action = ordinary
            removals = []
            if start_force == 'alternative':
                action = next((a for a in actions if first_site(current, a['text']) != event['ordinary_site']), None)
            if start_force == 'restore' and not ordinary:
                termination = 'NO_ORDINARY_OPTION'
                break
            if option[0] == 'restore' and ordinary:
                reduced, chain = self.remove(current, option[1], self.max_checks)
                event['speculative_removal_checks'] = chain
                if reduced is not None:
                    branches, rebuild = self.actions(reduced, row, event['seed'], limit=self.max_checks)
                    event['generation'].append(rebuild)
                    if branches and (start_force == 'restore' or branches[0]['quality']['balanced'] > before):
                        action, base, removals, pool = branches[0], reduced, chain, rebuild
                    elif start_force == 'restore':
                        action = None
                elif start_force == 'restore':
                    action = None
                event['early_rollback_committed'] = bool(removals)
            if start_force != 'auto' and action is None:
                termination = ('BUDGET' if not self.available() else
                               'NO_ALTERNATIVE_SITE' if start_force == 'alternative' else
                               'NO_CHECKED_REBUILD' if start_force == 'restore' else 'NO_ORDINARY_OPTION')
                break
            if start_force == 'auto' and (action is None or action['quality']['balanced'] <= before):
                action = None
                # Retain the one-/two-part reactive baseline in every cell.
                for depth in self.cfg['rollback_depths']:
                    if depth > max_cut:
                        continue
                    reduced, chain = self.remove(current, depth, self.max_checks)
                    if reduced is None:
                        break
                    branches, rebuild = self.actions(reduced, row, event['seed']+100003*depth)
                    event['generation'].append(rebuild)
                    if branches and branches[0]['quality']['balanced'] > before:
                        action, base, removals, pool = branches[0], reduced, chain, rebuild
                        break
            if action is None:
                termination = 'BUDGET' if not self.available() else 'NO_IMPROVING_CHECKED_PLAN'
                break
            action['prompt'] = pool['generation'].get('exact_prompt')
            if action['prompt']:
                from bricknet.tree import i2id
                # The sampler prepended the first ID for generation only.
                forced_prefix = i2id(len(base.part_ids))
                assert action['prompt'].endswith(forced_prefix)
                action['prompt'] = action['prompt'][:-len(forced_prefix)]
            current = self.install(current, base, action, removals, row, commits)
            event['checks_spent'] = self.counts['checker_requests']-requests
        return self.finish(start, current, row, commits, events, termination)

    def finish(self, start, current, row, commits, events, termination):
        if termination != 'UNQUALIFIED':
            initial_proxy = self._score(start, row)
            final_proxy = self._score(current, row)
        else:
            initial_proxy = final_proxy = None
        return {'initial_graph': graph_payload(start), 'final_graph': graph_payload(current),
                'protected_prefix': graph_payload(self.protected), 'initial_check': self.initial,
                'initial_proxy': initial_proxy, 'final_proxy': final_proxy, 'termination': termination,
                'commits': commits, 'events': events, 'counts': dict(self.counts),
                'operation_trace': self.operation_trace, 'visual_usage': self.visual.calls,
                'elapsed_seconds': time.monotonic()-self.started, 'cold_wall_seconds': self.budget_seconds()}

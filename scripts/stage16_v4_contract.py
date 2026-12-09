#!/usr/bin/env python3
"""CPU contracts for revised state selection and real-supervision accounting.

These validators consume receipts/schedules; they do not generate, check physics,
train models, or certify numerical gradients. Execution smoke remains required.
"""
from collections import Counter
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def retained(prefix, graph):
    n = len(prefix['part_ids'])
    if len(graph['part_ids']) < n:
        raise ValueError('Protected prefix shortened')
    for key in ('part_ids', 'colors', 'transforms'):
        if graph[key][:n] != prefix[key]:
            raise ValueError('Retained identity/color/world pose changed')
    if graph['edges'][:len(prefix['edges'])] != prefix['edges']:
        raise ValueError('Retained edge rows changed')


def select_states(raw):
    """Choose earliest committed size bins and a checked speculative reduction.

    Validate installation against event/action/check chains before selecting.
    Proxy values are never read. No state is physically rechecked here.
    """
    initial = raw['initial_graph']
    if len(initial['part_ids']) != 4:
        raise ValueError('Expected registered four-part origin')
    missing = lambda reason: {'status': 'MISSING', 'reason': reason}
    slots = {name: missing('INITIAL_NOT_QUALIFIED') for name in ('initial4', 'grown8', 'grown12', 'rollback')}
    if raw['initial_check'] is None or raw['initial_check']['status'] != 'PASS':
        if raw.get('commit_records'):
            raise ValueError('Unqualified origin has installed continuation')
        return slots
    trace = {t['check_id']: t for t in raw['operation_trace']}
    if len(trace) != len(raw['operation_trace']):
        raise ValueError('Duplicate check identifiers')
    initial_receipts = [t for t in trace.values() if t['operation'] == 'INITIAL_QUALIFICATION']
    if len(initial_receipts) != 1 or initial_receipts[0]['endpoint'] != initial or initial_receipts[0]['receipt'] != raw['initial_check'] or raw['initial_check'].get('physics', {}).get('status') != 'PASS':
        raise ValueError('Origin qualification receipt missing or inconsistent')
    commits = raw['commit_records']
    current, ci = initial, 0
    committed, reductions = [], []

    def checked(check_id, parent, operation, installed):
        t = trace[check_id]
        if t['operation'] != operation or t['parent'] != parent:
            raise ValueError('Receipt parent/operation mismatch')
        if t['status'] != 'PASS' or t['receipt']['status'] != 'PASS' or t['receipt'].get('physics', {}).get('status') != 'PASS':
            raise ValueError('Selected state requires explicit static PASS')
        if installed and not t['installed']:
            raise ValueError('Chosen plan uses uninstalled receipt')
        endpoint = t['endpoint']
        retained(initial, endpoint)
        if operation == 'ADD':
            retained(parent, endpoint)
            if len(endpoint['part_ids']) != len(parent['part_ids']) + 1:
                raise ValueError('Addition is not one part')
        elif operation == 'REMOVE_GENERATED_SUFFIX':
            if len(endpoint['part_ids']) != len(parent['part_ids']) - 1:
                raise ValueError('Removal is not one part')
            for key in ('part_ids', 'colors', 'transforms'):
                if endpoint[key] != parent[key][:-1]:
                    raise ValueError('Removal changed retained generated parts')
        return endpoint

    for ei, event in enumerate(raw['events']):
        if event['parent'] != current:
            raise ValueError('Event is not based on current installed state')
        reduced, reduction_ids = current, []
        for recovery in event.get('recoveries', []):
            t = trace[recovery['check_id']]
            if recovery['status'] != t['status']:
                raise ValueError('Recovery status mismatch')
            if recovery['status'] != 'PASS':
                break
            reduced = checked(recovery['check_id'], reduced, 'REMOVE_GENERATED_SUFFIX', False)
            if reduced != recovery['reduced_graph']:
                raise ValueError('Reduced state mismatch')
            reduction_ids.append(recovery['check_id'])
            reductions.append({'graph': reduced, 'check_ids': list(reduction_ids), 'event': ei,
                               'installed': t['installed'], 'lineage': 'checked reduction from installed event parent'})
        plan = event.get('chosen_plan')
        if plan is None:
            continue
        for check_id in plan['removal_check_ids']:
            if check_id not in reduction_ids:
                raise ValueError('Installed removal missing recovery receipt')
            current = checked(check_id, current, 'REMOVE_GENERATED_SUFFIX', True)
        for action in plan['actions']:
            start = current
            if not action['check_ids']:
                raise ValueError('Empty installed addition chain')
            for check_id in action['check_ids']:
                current = checked(check_id, current, 'ADD', True)
            if ci >= len(commits):
                raise ValueError('Missing commit record')
            commit = commits[ci]
            if commit['parent'] != start or commit['endpoint'] != current or commit['check_ids'] != action['check_ids'] or commit['decision'] != ei:
                raise ValueError('Commit disagrees with checked chosen plan')
            committed.append({'graph': current, 'check_ids': list(action['check_ids']), 'commit_index': ci,
                              'event': ei, 'installed': True, 'lineage': 'installed checked construction'})
            ci += 1
        if current != plan['endpoint']:
            raise ValueError('Plan endpoint mismatch')
    if ci != len(commits) or current != raw['final_graph']:
        raise ValueError('Unbound commit or final state')
    slots['initial4'] = {'status': 'SELECTED_PENDING_RECHECK', 'graph': initial, 'origin': True}
    seen = {digest(initial)}
    for name, lo, hi in [('grown8', 8, 12), ('grown12', 12, 49)]:
        candidates = [r for r in committed if lo <= len(r['graph']['part_ids']) < hi]
        if not candidates:
            reason = 'THRESHOLD_SKIPPED' if any(len(r['graph']['part_ids']) >= hi for r in committed) else 'THRESHOLD_NOT_REACHED'
            slots[name] = missing(reason)
        else:
            candidate = candidates[0]
            if len(candidate['graph']['part_ids']) == 48:
                slots[name] = missing('STATE_AT_PART_CAP')
            else:
                slots[name] = {'status': 'SELECTED_PENDING_RECHECK', **candidate}
                seen.add(digest(candidate['graph']))
    eligible = [r for r in reductions if len(r['graph']['part_ids']) >= 5]
    distinct = [r for r in eligible if digest(r['graph']) not in seen]
    slots['rollback'] = ({'status': 'SELECTED_PENDING_RECHECK', **distinct[0]} if distinct else
                         missing('DUPLICATE_STATE' if eligible else 'NO_CHECKED_ROLLBACK'))
    return slots


def audit_supervision(schedules, *, steps=1024, block=32, total_tolerance=.01, block_tolerance=.05):
    """Validate compiled full-target schedules, not inferred forward exposure.

    Record schema: step, role(common/auxA/auxB), source_group, row_id,
    target_ids (unpadded complete target), loss_weight, objective.
    All selected target positions must enter the specified real loss.
    """
    if set(schedules) != {'R0', 'R1', 'C0', 'C1'}:
        raise ValueError('Four registered arms required')
    canonical = lambda records: [{k: v for k, v in r.items() if k != 'arm'} for r in records]
    for a, b in [('R0', 'R1'), ('C0', 'C1')]:
        if canonical(schedules[a]) != canonical(schedules[b]):
            raise ValueError('Geometry pair schedule mismatch')
    common = [[r for r in schedules[a] if r['role'] == 'common'] for a in ('R0', 'R1', 'C0', 'C1')]
    if any(canonical(rows) != canonical(common[0]) for rows in common[1:]):
        raise ValueError('Common structural rows differ')
    tokens, counters = {}, {}
    for arm, rows in schedules.items():
        tokens[arm] = {role: [0] * steps for role in ('common', 'auxA', 'auxB')}
        counters[arm] = Counter()
        for r in rows:
            role, step = r['role'], r['step']
            if role not in tokens[arm] or not 0 <= step < steps:
                raise ValueError('Invalid role/step')
            ids = r['target_ids']
            if not ids or any(type(t) is not int or t < 0 for t in ids) or r.get('target_clipped', False) or r.get('padding_tokens', 0):
                raise ValueError('Only complete nonpadding targets count')
            expected_weight = {'common': 1., 'auxA': .25, 'auxB': .1}[role]
            if r['loss_weight'] != expected_weight:
                raise ValueError('Zero or incorrect loss weight cannot count as supervision')
            objective = 'rank' if arm.startswith('C') and role == 'auxB' else 'CE'
            if r['objective'] != objective:
                raise ValueError('Unexpected loss objective')
            tokens[arm][role][step] += len(ids)
            counters[arm][(step, role)] += 1
        for step in range(steps):
            if counters[arm][step, 'common'] != 4 or any(counters[arm][step, role] == 0 for role in ('auxA', 'auxB')):
                raise ValueError('Missing real training stream at an update')
            if arm.startswith('C') and (counters[arm][step, 'auxA'] != 1 or counters[arm][step, 'auxB'] != 2):
                raise ValueError('Checked arm needs one positive and both pair targets')
    ratios = {}
    for a, b in [('R0', 'C0'), ('R1', 'C1')]:
        for role in ('auxA', 'auxB'):
            x, y = tokens[a][role], tokens[b][role]
            gap = abs(sum(x) - sum(y)) / sum(y)
            if gap > total_tolerance:
                raise ValueError('Total gradient-token budget mismatch')
            for i in range(0, steps, block):
                block_gap = abs(sum(x[i:i+block]) - sum(y[i:i+block])) / sum(y[i:i+block])
                if block_gap > block_tolerance:
                    raise ValueError('Block gradient-token budget mismatch')
            ratios[f'{a}:{b}:{role}'] = gap
    return {'status': 'PASS', 'total_gradient_tokens': {a: {r: sum(n) for r, n in roles.items()} for a, roles in tokens.items()},
            'relative_gaps': ratios, 'scope': 'Compiled target/loss accounting; numerical-gradient and physical-data audits still required'}

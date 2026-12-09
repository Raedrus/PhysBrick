"""Reconstruct operation-matched intervention labels from checked branch receipts."""

from collections import Counter

from stage15_common import read, sha
from stage16_v4_contract import digest, retained
from e2brick_plus.completion import balanced_score
from e2brick_plus.operation_value import OPERATIONS

ROLES = ('no_episode', 'relevant', 'plausible')


def audit_branch(branch, fork, op, role, episode_id, spec):
    initial = branch['initial_check']
    assert branch['initial_graph'] == fork['fork'] and branch['protected_prefix'] == fork['row']['parent']
    assert len(branch['operation_trace']) == branch['counts'].get('checker_requests', 0)
    commits, checks, events = (branch[k] for k in ('commits','operation_trace','events'))
    cursor = fork['fork']
    for commit in commits:
        assert commit['parent'] == cursor
        for i in commit['removal_check_ids'] + commit['check_ids']:
            check = checks[i]
            assert check['check_id']==i and check['status']==check['receipt']['status']=='PASS'
            assert check['installed'] and check['parent']==cursor
            cursor = check['endpoint']
        assert cursor == commit['endpoint']
        retained(fork['row']['parent'], cursor)
    assert cursor == branch['final_graph']
    first = commits[0] if commits else None
    first_trace = events[0] if events else {}
    assert not first_trace or first_trace['seed'] == fork['seed']
    if first:
        cut = len(first['removal_check_ids'])
        assert cut == int(op=='restore')
        if op=='continue':
            assert first['check_ids']==first_trace['ordinary_check_ids']
        if op=='alternative':
            assert first['site'] != first_trace['ordinary_site']
    proxy = branch['final_proxy']
    if proxy:
        assert abs(balanced_score(proxy['clause_logits'])-proxy['balanced'])<1e-6
        if commits:
            assert commits[-1]['quality']['graph_sha256'] == proxy['graph_sha256']
    prompts = []
    for event in events:
        block = []
        for call in event['generation']:
            meta = call['generation']
            assert meta.get('episode_id')==episode_id
            block.append({key:meta.get(key) for key in
                         ('episode_id','prompt_tokens','generated_tokens','prompt_match_target',
                          'matching_prompt_length','conditioning_graph')})
        prompts.append(block)
    state = branch['termination']
    return dict(role=role, operation=op, termination=state,
                availability=('OBSERVED_CHECKED_ACTION' if first else state),
                initial_check_status=initial['status'] if initial else 'NOT_RUN',
                initial_receipt=initial['receipt'] if initial else None,
                ordinary_admissible=first_trace.get('ordinary_admissible'),
                ordinary_site=first_trace.get('ordinary_site'),
                ordinary_admissible_options=first_trace.get('ordinary_admissible_options', []),
                first_action=({k:first[k] for k in ('site','program','check_ids','removal_check_ids')}
                              if first else None),
                first_endpoint_sha256=digest(first['endpoint']) if first else None,
                followup_commit_status=('VERIFIED_INSTALLED' if len(commits)>1 else
                    'SEARCH_WITHOUT_INSTALLATION' if len(events)>1 else 'UNREACHED'),
                external_attachment='NO_INDEPENDENT_TARGET_IN_TRAIN_RECEIPT',
                final_proxy=proxy['balanced'] if proxy else None,
                final_graph_sha256=digest(cursor),
                budget=dict(registered=spec, spent=branch['counts'], checks_by_status=dict(Counter(c['status'] for c in checks)),
                            cold_wall_seconds=branch['cold_wall_seconds']),
                censored=state=='BUDGET' or any(call.get('censored',False) for e in events for call in e['generation']),
                prompts=prompts)


def prompt_match(a, b):
    """Compare like conditioning states in the forced first operation.

    Later continuation can legitimately have different observed prefixes.
    """
    aa = a['prompts'][0] if a['prompts'] else []
    bb = b['prompts'][0] if b['prompts'] else []
    equal_base = []
    for x, y in zip(aa, bb):
        if x['conditioning_graph']==y['conditioning_graph']:
            equal_base.append(bool(x['matching_prompt_length'] and y['matching_prompt_length']
                                   and x['prompt_tokens']==y['prompt_tokens']))
    return bool(equal_base and all(equal_base))


def reconstruct(paths, memory, spec):
    branches, pairs = [], []
    for path in paths:
        raw = read(path)
        query = raw['row']['case']
        provenance = dict(path=str(path),sha256=sha(path))
        assert query['split']=='TRAIN'
        audits = {}
        for role in ROLES:
            episode_id = raw['episode_ids'][role]
            ep = memory.get(episode_id)
            assert (role=='no_episode')==(ep is None)
            assert ep is None or (ep['source_id'] != query['source_id'] and ep['group_id'] != query['group_id'])
            identity = dict(id=ep['id'], source=ep['source_id'],group=ep['group_id'],
                            provenance=ep['provenance']) if ep else None
            for op in OPERATIONS:
                audit = audit_branch(raw['arms'][role][op], raw, op, role, episode_id, spec)
                record = dict(audit, source=query['source_id'],family=query['group_id'],seed=raw['seed'],donor=identity,
                              fork_sha256=digest(raw['fork']),provenance=dict(provenance,receipt_pointer=f'/arms/{role}/{op}'))
                branches.append(record)
                audits[role,op] = record
        for op in OPERATIONS:
            base = audits['no_episode',op]
            matched = prompt_match(audits['relevant',op], audits['plausible',op])
            for role in ROLES[1:]:
                test = audits[role,op]
                if base['censored'] or test['censored']:
                    status = 'CENSORED'
                elif base['first_action'] is None or test['first_action'] is None:
                    status = 'OPERATION_NOT_OBSERVED_IN_BOTH_ARMS'
                elif not matched:
                    status = 'HISTORY_PROMPTS_UNMATCHED'
                else:
                    status = 'OBSERVED'
                gain = (test['final_proxy']-base['final_proxy']) if status=='OBSERVED' else None
                pairs.append(dict(source=query['source_id'],family=query['group_id'],fork_sha256=test['fork_sha256'],
                    seed=raw['seed'],role=role,operation=op,donor=test['donor'],
                    baseline=base['provenance'],episode=test['provenance'],history_control_matched=matched,
                    baseline_proxy=base['final_proxy'],episode_proxy=test['final_proxy'],gain=gain,status=status))
    return branches, pairs

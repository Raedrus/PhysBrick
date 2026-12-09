"""Verify denominators, checked DEV outcomes and artifact identities."""

from collections import Counter
from itertools import product
from statistics import median
from pathlib import Path
import sys

from stage15_common import ROOT, read, sha
from stage16_v4_contract import retained
from future_options_discover import atomic_dump
from register_operation_value import PILOT, REFINEMENT
from run_operation_value import verify_registration
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.learning_data import solver_attempts_from_receipt
import numpy as np


def target_present(payload, goal):
    graph = graph_from_payload(payload)
    site = tuple(goal['site'])
    for edge in graph.edges:
        a = int(edge['a']), int(edge['a_conn'])
        b = int(edge['b']), int(edge['b_conn'])
        if site not in (a, b) or str(edge['family']) != 'stud':
            continue
        child, port = b if site == a else a
        if (port == goal['child_port'] and graph.part_ids[child] == goal['part_id']
                and graph.colors[child] == goal['color']
                and np.allclose(graph.transforms[child], goal['pose'], atol=1e-4, rtol=0)):
            return True
    return False


def followup_status(outcome):
    """Resolve a skipped static solve using the separate observed gates."""
    status = outcome['status']
    if status == 'PASS':
        return status
    receipt = outcome.get('receipt') or {}
    for gate in ('connection','collision','edge_realization','pose'):
        if receipt.get(gate,{}).get('status') == 'FAIL':
            return gate.upper()+'_FAIL'
    if status=='FAIL' and receipt.get('physics',{}).get('status')=='FAIL':
        return 'STATIC_FAIL'
    return status


def statistics(panel, arms):
    scores = {}
    for arm in arms:
        x = [r['arms'][arm] for r in panel]
        ranks = [v['rank'] for v in x if v.get('rank') is not None]
        scores[arm] = dict(
            outcome=dict(Counter(v['status'] for v in x)),
            installations=len(ranks), median_installed_rank=median(ranks) if ranks else None,
            edits=dict(Counter(v.get('edit') or 'UNINSTALLED' for v in x)),
            actual_installed_rollback=sum(v.get('installed_removals',0) for v in x),
            removal_checks=sum(v.get('checked_removals',0) for v in x),
            checker_requests=sum(v.get('checker_requests',0) for v in x),
            solver_calls=sum(v.get('solver_calls',0) for v in x),
            generated_tokens=sum(v.get('generated_tokens',0) for v in x),
            chose_history=sum(v.get('episode') is not None for v in x),
            provisional_has_passing_target=sum(v.get('availability',{}).get('provisional',{}).get('target_pass',0)>0 for v in x),
            provisional_top_passes_target=sum(bool(v.get('availability',{}).get('provisional',{}).get('top_target_pass')) for v in x),
            prompt_match=dict(Counter(str(c['matched']) for v in x for c in v.get('prompt_matching_checks',[]))))
    return dict(denominator=len(panel),family_count=len({r['family'] for r in panel}),arms=scores)


def exact_paths(data, subset):
    return {row['case']['source_id']:row for row in data['cohort'][subset]}


def audit(run):
    spec = verify_registration(run)
    cohort = read(run/'COHORT.json')
    train, dev = (exact_paths(cohort,s) for s in ('TRAIN','DEV'))
    reconstruction = read(run/'RECONSTRUCTED_63.json')
    assert len(reconstruction['branches'])==63 and len(reconstruction['pairs'])==42
    trained = {b['family'] for b in reconstruction['branches']} | {r['case']['group_id'] for r in train.values()}
    dev_families = {r['case']['group_id'] for r in dev.values()}
    assert trained.isdisjoint(dev_families)
    for r in dev.values():
        assert r['target']['reference_check']['status']=='PASS'
        assert all(e['group'] not in dev_families for e in r['donors']['rankings'])
        retained(r['parent'],r['fork'])
    fit = read(run/'FIT_AND_RELOAD.json')
    head = run/'operation_heads.pt'
    assert fit['exact_cpu_and_target_gpu_reload'] and fit['head_sha256']==sha(head)
    assert len({v['updates'] for v in fit['metrics'].values()})==1
    assert len({v['visits'] for v in fit['metrics'].values()})==1
    assert all(v['family'] in trained for v in fit['encoded_training_rows'])
    summary = read(run/'DEV_SUMMARY.json')
    assert read(run/'FROZEN_DIRECTIONAL.json')['checkpoint_sha256']==sha(REFINEMENT/'decision.pt')
    cases = product(dev, spec['dev_seeds'])
    arms = spec['arms']
    checks = Counter()
    paired = {a:Counter() for a in arms[1:]}
    tracked = {a:Counter() for a in arms}
    diagnostic_sources, normalized = [], []
    for sid,seed in cases:
        case = read(run/'dev'/f'{sid}_{seed}.json')
        row = dev[sid]
        evidence, panel = case['evidence'], case['summary']
        assert set(evidence)==set(arms)
        assert case['target']==row['target']
        eligible = [c for c in case['oracle'] if c['first_edit_pass']]
        raw = {r['followup']['status'] for r in eligible}
        assert panel['diagnostic']==({'PASS','FAIL'} <= raw)
        pass_action = next((c for c in eligible if followup_status(c['followup'])=='PASS'),None)
        fail_action = next((c for c in eligible if followup_status(c['followup']).endswith('FAIL')),None)
        is_diagnostic = pass_action is not None and fail_action is not None
        arm_status = {k:dict(v) for k,v in panel['arms'].items()}
        witness = None
        if is_diagnostic:
            diagnostic_sources.append([sid,seed])
            witness = [dict(cut=c['cut'],program=c['program'],status=followup_status(c['followup']))
                       for c in (pass_action,fail_action)]
        normalized.append(dict(panel,diagnostic=is_diagnostic,raw_diagnostic=panel['diagnostic'],
                               diagnostic_action_witness=witness,arms=arm_status))
        for mode in arms:
            data = evidence[mode]
            if 'trial' not in data:
                assert data['status']=='TWO_DONORS_UNAVAILABLE'
                continue
            trial = data['trial']
            checks[mode] += len(trial['operation_trace'])
            arm_status[mode]['solver_calls'] = sum(solver_attempts_from_receipt(t['receipt'])
                                                   for t in trial['operation_trace'])
            assert trial['initial_graph']==row['fork']
            assert len(trial['operation_trace']) <= spec['checker_requests_per_arm']
            assert data['used_generation_calls'].get('complete',0)<=spec['completion_calls_per_arm']
            assert data['used_generation_calls'].get('propose',0)<=spec['max_cut']+1
            retained(row['parent'],trial['final_graph'])
            commit = trial['commits'][0] if trial['commits'] else None
            if not commit:
                assert data['installed'] is None and trial['final_graph']==row['fork']
                continue
            cursor = row['fork']
            for check_id in commit['removal_check_ids']+commit['check_ids']:
                event = trial['operation_trace'][check_id]
                assert event['parent']==cursor and event['status']=='PASS' and event['installed']
                cursor = event['endpoint']
            assert cursor==commit['endpoint']==trial['final_graph']
            outcome = data['followup']
            assert outcome['status']==panel['arms'][mode]['status']
            arm_status[mode].update(status=followup_status(outcome),raw_checker_status=outcome['status'])
            if outcome['status']=='PASS':
                if outcome['mode']=='EXACT_TARGET_ALREADY_INSTALLED':
                    assert target_present(trial['final_graph'], row['target'])
                    tracked[mode]['exact_target_already_installed'] += 1
                else:
                    assert outcome['receipt']['status']=='PASS' and outcome['receipt']['collision']['status']=='PASS'
                    assert target_present(outcome['endpoint'], row['target'])
                    tracked[mode]['checked_later_attachment'] += 1
            elif outcome['receipt'] is not None:
                tracked[mode][f"followup_{outcome['status']}_{outcome['receipt'].get('reason')}"] += 1
        for comparison in arms[1:]:
            a = panel['arms']['operation']['status']=='PASS'
            b = panel['arms'][comparison]['status']=='PASS'
            paired[comparison]['both_PASS' if a and b else 'operation_only_PASS' if a else
                               'comparison_only_PASS' if b else 'neither_PASS'] += 1
    assert summary['groups']['all']['denominator']==len(dev)*len(spec['dev_seeds'])
    assert summary['groups']['diagnostic']['denominator']==sum(r['raw_diagnostic'] for r in normalized)
    atomic_dump(run/'DEV_AUDITED_SUMMARY.json',
                dict(all=statistics(normalized,arms),
                     diagnostic=statistics([r for r in normalized if r['diagnostic']],arms),
                     per_start=normalized,
                     decision_rule='PASS vs witnessed collision, connection or static rejection; preserve raw checker status separately'))
    runtime = [read(p) for p in sorted((run/'saved_starts').glob('*.json'))]
    assert len(runtime)==14
    assert all(r['selection'] is not None and 'predictions' in r['selection'] for r in runtime)
    seed_files = sorted((run/'dev').glob('*.json'))
    artifacts = [*seed_files,*sorted((run/'saved_starts').glob('*.json')),
                 *sorted((run/'train').glob('*.json')),
                 *[run/p for p in ('EXPERIMENT_REGISTRATION.json','COHORT.json','RECONSTRUCTED_63.json',
                   'TRAIN_EXTENSION.json','FIT_AND_RELOAD.json','FROZEN_DIRECTIONAL.json','DEV_SUMMARY.json','DEV_AUDITED_SUMMARY.json',
                   'FOCUSED_TESTS.log','FULL_TESTS.log','RUNTIME_REGISTRATION.json','RUN.log','operation_heads.pt')],
                 Path(__file__)]
    stage16 = read(ROOT/'outputs/stage16/V4_STATUS.json')
    prior_registry = read(PILOT/'registered_manifest.json')
    parent = Path(prior_registry['parent'])
    frozen_parent = {}
    for p in (parent/'adapter_model.safetensors', parent/'adapter_config.json'):
        frozen_parent[str(p)] = sha(p)
        assert frozen_parent[str(p)] == prior_registry['bindings'][str(p)]
    atomic_dump(run/'FINAL_AUDIT.json',dict(
        registered_train_sources=list(train),registered_dev_sources=list(dev),
        dev_check_requests=dict(checks),diagnostic_sources_and_seeds=diagnostic_sources,
        independent_target_statuses={k:dict(v) for k,v in tracked.items()},
        paired_success_against_operation={k:dict(v) for k,v in paired.items()},
        saved_starts=dict(runs=len(runtime),selected_history=sum(r['selected_episode'] is not None for r in runtime),
                          installed=sum(r['installed'] is not None for r in runtime),
                          actual=dict(Counter(r['actual_operation'] for r in runtime if r['actual_operation']))),
        frozen_parent=frozen_parent,
        frozen_native={str(p.relative_to(REFINEMENT)): sha(p) for p in
                       [REFINEMENT/'decision.pt',REFINEMENT/'native/geometry.pt',
                        REFINEMENT/'native/adapter/adapter_model.safetensors']},
        protected_stage16=dict(training=stage16['training'],
                               protected_opened=stage16['protected_evaluation_opened'],
                               active=stage16['active_experiment_jobs']),
        input_bindings=len(read(run/'EXPERIMENT_REGISTRATION.json')['bindings']),
        output_bindings={str(p.relative_to(ROOT)):sha(p) for p in artifacts}))
    print('Verified', len(artifacts), 'artifacts,',len(dev),'DEV families,',len(diagnostic_sources),'diagnostic starts')


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve())

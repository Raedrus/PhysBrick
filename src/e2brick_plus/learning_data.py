"""Separate observed decision inputs from future outcome targets."""


def solver_attempts_from_receipt(receipt):
    physics=receipt.get('physics',{})
    equilibrium=physics.get('equilibrium',{})
    # An optimal ideal LP always proceeds to a second, capacity LP. The
    # latter's status can be absent from an UNKNOWN numerical-witness result.
    if 'solver_status' in equilibrium:
        return 1+int(equilibrium.get('status')=='PASS')
    return int(physics.get('reason')=='solver_exception')


def equilibrium_load_event(branch):
    checks=[c for step in branch['steps'] for trial in step['trials'] for c in trial['checks']]
    statuses=[c['receipt']['physics']['status'] for c in checks if 'physics' in c['receipt']]
    if 'FAIL' in statuses:
        return {'value':1,'mask':True,'reason':'observed_equilibrium_or_connector_load_rejection'}
    if branch['censored'] or any(c['status']=='UNKNOWN' for c in checks) or 'UNKNOWN' in statuses:
        return {'value':None,'mask':False,'reason':'unknown_or_censored_physical_exposure'}
    if statuses and all(s=='PASS' for s in statuses):
        return {'value':0,'mask':True,'reason':'complete_observed_physics_checks_passed'}
    return {'value':None,'mask':False,'reason':'no_equilibrium_or_load_check_observed'}


def learning_row(parent,branch,caption,horizon):
    attempt=next(a for a in parent['attempts'] if a['candidate_index']==branch['candidate_index'])
    observed_checks=[]
    for c in attempt['checks']:
        receipt=c['receipt'];physics=receipt.get('physics',{})
        observed_checks.append({'status':c['status'],'reason':c['reason'],
            'capacity_multiplier':physics.get('connector_load',{}).get('minimum_capacity_multiplier'),
            'parts':receipt.get('parts'),'joints':receipt.get('joints'),
            'ground_contacts':receipt.get('ground_contacts'),'body_contacts':receipt.get('body_contacts')})
    future=[c for step in branch['steps'] for trial in step['trials'] for c in trial['checks']]
    return {'sample_id':parent['case']['id']+'_candidate_'+str(branch['candidate_index']),
        'features':{'caption':caption,'observed_parent':parent['parent'],'candidate_endpoint':attempt['endpoint'],
            'retained_part_count':attempt['retained_part_count'],'added_part_count':attempt['added_part_count'],
            'mode':attempt['mode'],'mechanism':attempt['mechanism'],'caption_retrieval_score':attempt['caption_jaccard'],
            'observed_candidate_checks':observed_checks,'remaining_program_steps':horizon},
        'targets':{'future_equilibrium_or_load_rejection':equilibrium_load_event(branch),
            'future_checker_requests':{'value':branch['labels']['future_checker_requests'],'mask':branch['labels']['cost_mask']},
            'future_solver_calls':{'value':sum(solver_attempts_from_receipt(c['receipt']) for c in future),'mask':branch['labels']['cost_mask']},
            'goal_progress':{'value':None,'mask':False,'reason':'open_ended_goal_quality_target_pending; exact_reference_F1_is_diagnostic_only'}},
        'provenance':{'source_id':parent['case']['source_id'],'group_id':parent['case']['group_id'],
            'split':parent['case']['pilot_split'],'program_group_id':branch['program_group_id'],
            'common_parent_sha256':parent['common_parent_sha256'],'termination':branch['termination'],
            'censored':branch['censored'],'exclude_from_model_inputs':True}}

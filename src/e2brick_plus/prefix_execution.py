"""Committed sampled-program execution with an explicit learned STOP vote."""
import time
from collections import Counter
import numpy as np
from .decisions import graph_payload,subgraph
from .dataset import graph_fingerprint
from .forest_geometry import edge_keys,branch_receipt
from .learning_data import solver_attempts_from_receipt


def execute(parent,caption,case,arm,cfg,propose,verify,visual,feedback=None):
    started=time.monotonic();current=parent;seen={graph_fingerprint(parent)}
    counts=Counter();costs=Counter();steps=[]
    def check(g,phase):
        tick=time.monotonic();receipt=verify(g);costs['checker_seconds']+=time.monotonic()-tick
        counts['checker_requests']+=1;counts['solver_attempts']+=solver_attempts_from_receipt(receipt)
        counts['rollback_checker_requests']+=phase=='rollback';counts[receipt['status']]+=1
        return {'phase':phase,'status':receipt['status'],'reason':receipt['reason'],'graph_sha256':graph_fingerprint(g),'receipt':receipt}
    initial=check(current,'initial_parent');termination='DECISION_HORIZON_REACHED'
    if initial['status']!='PASS':termination='PARENT_NOT_QUALIFIED'
    else:
        for decision in range(cfg['maximum_program_decisions']):
            if time.monotonic()-started>=cfg['per_trial_wall_seconds']:termination='WALL_BUDGET';break
            if counts['checker_requests']>=cfg['maximum_checker_requests_per_trial']:termination='CHECKER_BUDGET';break
            tick=time.monotonic();actions,meta,stop=propose(current,decision)
            costs['proposal_seconds']+=time.monotonic()-tick
            event={'decision':decision,'parent_sha256':graph_fingerprint(current),'generation':meta,'attempts':[],'chosen_candidate_index':None}
            steps.append(event)
            if stop:termination='LEARNED_STOP';break
            accepted=[]
            for action in actions[:cfg['candidate_attempt_cap_per_decision']]:
                g=action['graph'];retained=action['retained_part_count']
                assert len(parent.part_ids)<=retained<=len(current.part_ids)
                assert g.part_ids[:retained]==current.part_ids[:retained] and g.colors[:retained]==current.colors[:retained]
                assert np.array_equal(g.transforms[:retained],current.transforms[:retained])
                assert edge_keys(subgraph(current,range(retained))).issubset(edge_keys(g))
                if graph_fingerprint(g) in seen:counts['skipped_cycles']+=1;continue
                required=len(current.part_ids)-retained+len(g.part_ids)-retained
                if counts['checker_requests']+required>cfg['maximum_checker_requests_per_trial']:break
                observed=[]
                for size in range(len(current.part_ids)-1,retained-1,-1):
                    observed.append(check(subgraph(current,range(size)),'rollback'))
                    if observed[-1]['status']!='PASS':break
                if not observed or observed[-1]['status']=='PASS':
                    for size in range(retained+1,len(g.part_ids)+1):
                        observed.append(check(subgraph(g,range(size)),'add'))
                        if observed[-1]['status']!='PASS':break
                record={k:v for k,v in action.items() if k!='graph'}
                record.update(endpoint=graph_payload(g),checks=observed,status=observed[-1]['status'] if observed else 'UNKNOWN')
                event['attempts'].append(record)
                if record['status']=='PASS':accepted.append((len(event['attempts'])-1,action))
                if len(accepted)>=cfg['accepted_candidate_cap_per_decision'] or time.monotonic()-started>=cfg['per_trial_wall_seconds']:break
            if not accepted:
                if feedback:feedback(current,event['attempts'])
                event['outcome']='NO_ACCEPTED_SAMPLE';continue
            tick=time.monotonic()
            qualities=[visual(a['graph']) for _,a in accepted]
            choice=int(np.argmax([q['visual_max'] for q in qualities]));index,chosen=accepted[choice]
            costs['selection_seconds']+=time.monotonic()-tick
            event.update(chosen_candidate_index=index,accepted_candidate_indices=[i for i,_ in accepted],candidate_qualities=qualities,
                         branch_receipt=branch_receipt(current,chosen['graph'],chosen['retained_part_count']))
            if feedback:feedback(current,chosen)
            current=chosen['graph'];seen.add(graph_fingerprint(current));counts['commits']+=1
    return {'case':case,'arm':arm,'caption':caption,'initial_parent':graph_payload(parent),'initial_check':initial,'steps':steps,
            'termination':termination,'final_graph':graph_payload(current),'wall_seconds':time.monotonic()-started,
            'counts':dict(counts),'costs':dict(costs),'committed_programs':counts['commits']}

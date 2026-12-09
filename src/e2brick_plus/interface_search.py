"""Budgeted checked two-step plans, with exact retained edge serialization."""
from dataclasses import replace
import numpy as np
from .completion_execution import Construction
from .decisions import graph_payload
from .dataset import graph_fingerprint
from .forest_geometry import branch_receipt,edge_keys


def preserve_retained_edges(parent,endpoint):
    """Retain original rows verbatim; infer new contacts from full geometry."""
    if endpoint is None:return None
    old=edge_keys(parent)
    assert old.issubset(edge_keys(endpoint))
    new=[e for e in endpoint.edges if frozenset(((int(e['a']),int(e['a_conn'])),(int(e['b']),int(e['b_conn'])))) not in old]
    edges=np.concatenate([parent.edges,np.asarray(new,dtype=endpoint.edges.dtype)])
    return replace(endpoint,edges=edges)


def expansion_indices(actions,seed,beam=2):
    """Best current score plus an exploratory alternative; dips stay eligible."""
    if len(actions)<=beam:return list(range(len(actions)))
    best=int(np.argmax([a['quality']['balanced'] for a in actions]));others=[i for i in range(len(actions)) if i!=best]
    rng=np.random.default_rng(seed)
    return [best]+rng.choice(others,size=beam-1,replace=False).tolist()


def choose_plan(parent_score,plans):
    """Only checked terminal values rank a path; no monotonic-step restriction."""
    if not plans:return None
    best=max(plans,key=lambda p:p['score'])
    return best if best['score']>parent_score else None


class InterfaceConstruction(Construction):
    def __init__(self,*args,projector=None,features=None,**kwargs):
        super().__init__(*args,**kwargs);self.projector=projector;self.features=features

    def proposals(self,g,row,seed,force=True):
        from bricknet.tree import i2id
        from .prefix_program import prompt,realize_program
        from .forest_scaffold import aligned_scaffolds
        from .interface_decoder import generate_interface_programs
        sid=row['case']['source_id'];plans=aligned_scaffolds(g,np.asarray(self.mini[row['caption']]),self.bank,sid,row['case']['group_id'],maximum=1,retrieval_limit=3)
        base=prompt(g,row['caption'],plans[0].graph if plans else None);prefix=i2id(len(g.part_ids)) if force else ''
        f=self.features.encode(g,sid,self.visual) if self.projector is not None else None
        samples,meta=generate_interface_programs(self.model,self.tok,self.projector,f,base+prefix,self.decode,seed)
        actions=[];seen=set();stops=0
        for i,s in enumerate(samples):
            s['text']=prefix+s['text']
            try:
                endpoint,receipt=realize_program(g,s['text'],self.root/'data/resources',self.cfg['maximum_chunk_parts'],self.cfg['maximum_state_parts'])
                s['parse_receipt']=receipt
                if endpoint is None:stops+=1;continue
                endpoint=preserve_retained_edges(g,endpoint);digest=graph_fingerprint(endpoint)
                if digest in seen:s['duplicate']=True;continue
                seen.add(digest);actions.append({'graph':endpoint,'text':s['text'],'sample_index':i})
            except Exception as exc:s['parse_error']=str(exc)
        meta.update(samples=samples,STOP_samples=stops,forced_continuation=force,scaffold_source=plans[0].source_id if plans else None,
                    conditioning_graph=f['graph_sha256'] if f else None,port_ids=f['port_ids'] if f else [],
                    total_exposed_ports=f['total_exposed_ports'] if f else None,shared_decoder='explicit_KV_nucleus_v1')
        self.counts['generation_seconds']+=meta['seconds'];self.counts['generation_tokens']+=meta.get('generated_tokens',0)
        return actions,meta,stops>=self.cfg['samples_per_decision']/2

    def plan(self,g,row,seed,lookahead=True,remaining=6):
        score=self.visual.score(g,row['case']['source_id'])['balanced']
        accepted,root=self.accepted(g,row,seed,True)
        event={'parent':graph_payload(g),'root':root,'expansions':[],'STOP_score':score,'chosen_path':None}
        plans=[{'actions':[a],'score':a['quality']['balanced'],'root_attempt':a['attempt_index'],'child_attempt':None} for a in accepted]
        if lookahead and remaining>=2:
            for i in expansion_indices(accepted,seed,self.cfg['search_beam']):
                a=accepted[i]
                if not self.available():event['censored']=True;break
                if len(a['graph'].part_ids)>=self.cfg['maximum_state_parts']:continue
                children,child_event=self.accepted(a['graph'],row,seed+1000+int(i),True)
                event['expansions'].append({'root_attempt':a['attempt_index'],'event':child_event})
                plans.extend({'actions':[a,b],'score':b['quality']['balanced'],'root_attempt':a['attempt_index'],
                              'child_attempt':b['attempt_index']} for b in children)
        event['censored']=event.get('censored',False) or root.get('censored',False) or any(x['event'].get('censored',False) for x in event['expansions'])
        event['plans']=[{k:v for k,v in p.items() if k!='actions'} for p in plans]
        chosen=choose_plan(score,plans)
        if chosen:event['chosen_path']={k:v for k,v in chosen.items() if k!='actions'}
        return chosen,event

    def construct(self,g,row,seed,lookahead=True,decisions=None):
        sid=row['case']['source_id'];initial=self.visual.score(g,sid);current=g;events=[];commits=[];termination='HORIZON'
        maximum=self.cfg['maximum_decisions'] if decisions is None else decisions
        while len(commits)<maximum:
            if not self.available():termination='CENSORED_BUDGET';break
            if len(current.part_ids)>=self.cfg['maximum_state_parts']:termination='STATE_CAP';break
            chosen,event=self.plan(current,row,seed+len(events)*10000,lookahead,maximum-len(commits));events.append(event)
            if chosen is None:
                termination='CENSORED_BUDGET' if event['censored'] else 'VALUE_STOP';break
            # Every part in both chunks was checked in this exact world frame.
            for action in chosen['actions']:
                assert np.array_equal(action['graph'].transforms[:len(current.part_ids)],current.transforms)
                before=self.visual.score(current,sid)
                commits.append({'parent':graph_payload(current),'endpoint':graph_payload(action['graph']),'text':action['text'],
                    'quality_before':before,'quality_after':action['quality'],'branch_receipt':branch_receipt(current,action['graph'],len(current.part_ids)),
                    'checked_in_plan':True,'immediate_dip':action['quality']['balanced']<before['balanced']})
                current=action['graph']
        return {'initial_graph':graph_payload(g),'initial_quality':initial,'final_graph':graph_payload(current),
                'final_quality':self.visual.score(current,sid),'decisions':events,'commit_records':commits,
                'commits':len(commits),'termination':termination}

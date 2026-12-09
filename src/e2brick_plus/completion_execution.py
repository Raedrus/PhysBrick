"""Observed continuation trees and receding-horizon completion decisions."""
from pathlib import Path
import time
from collections import Counter
import numpy as np
from .decisions import graph_payload,subgraph
from .dataset import graph_fingerprint
from .prefix_program import prompt,realize_program
from .prefix_decoder import generate_programs
from .forest_geometry import branch_receipt,edge_keys
from .learning_data import solver_attempts_from_receipt
from .completion import balanced_score,observed_input


def observed_greedy_windows(result):
    """Executed two-decision outcomes; never label an unobserved tail."""
    steps=result['steps'];windows=[]
    for i,step in enumerate(steps):
        if step['chosen'] is None:continue
        following=steps[i+1:i+3]
        if len(following)<2 and result['termination'] not in ('VALUE_STOP','STATE_CAP'):continue
        if any(s.get('censored') or any(a['status']=='UNKNOWN' for a in s['attempts']) for s in following):continue
        endpoint=step['attempts'][step['chosen']]['endpoint'];future=endpoint
        for s in following:
            if s['chosen'] is not None:future=s['attempts'][s['chosen']]['endpoint']
        windows.append({'step':i,'parent':step['parent'],'endpoint':endpoint,'future':future,'following_decisions':len(following)})
    return windows


class Construction:
    def __init__(self,root,cfg,generator,tok,visual,bank,mini,profile):
        self.root,self.cfg,self.model,self.tok,self.visual,self.bank,self.mini,self.profile=Path(root),cfg,generator,tok,visual,bank,mini,profile
        from .stage9_io import read
        self.decode=read(self.root/'experiments/stage11_v1/protocol.json')['decoder']
        self.decode=dict(self.decode,samples_per_decision=cfg['samples_per_decision'])
        self.counts=Counter();self.records=[];self.started=time.monotonic();self.max_checks=0;self.wall=0
    def reset(self,checks,wall):self.counts=Counter();self.records=[];self.started=time.monotonic();self.max_checks=checks;self.wall=wall
    def available(self):return self.counts['checker_requests']<self.max_checks and time.monotonic()-self.started<self.wall
    def check(self,g):
        from .articulated_physics import evaluate_articulated_assembly
        tick=time.monotonic();r=evaluate_articulated_assembly(g,self.root/'data/resources',self.profile);r.pop('body_properties',None)
        self.counts['checker_seconds']+=time.monotonic()-tick;self.counts['checker_requests']+=1
        self.counts['solver_attempts']+=solver_attempts_from_receipt(r);self.counts[r['status']]+=1
        return r
    def proposals(self,g,row,seed,force=True):
        from bricknet.tree import i2id
        from .forest_scaffold import aligned_scaffolds
        sid=row['case']['source_id'];plans=aligned_scaffolds(g,np.asarray(self.mini[row['caption']]),self.bank,sid,row['case']['group_id'],maximum=1,retrieval_limit=3)
        base=prompt(g,row['caption'],plans[0].graph if plans else None)
        # A trailing standalone space changes the pretrained BPE boundary:
        # leave the leading-space part token to the frozen decoder.
        prefix=i2id(len(g.part_ids)) if force else ''
        samples,meta=generate_programs(self.model,self.tok,base+prefix,self.decode,seed)
        actions=[];seen=set();stops=0
        for i,s in enumerate(samples):
            s['text']=prefix+s['text']
            try:
                endpoint,receipt=realize_program(g,s['text'],self.root/'data/resources',self.cfg['maximum_chunk_parts'],self.cfg['maximum_state_parts'])
                s['parse_receipt']=receipt
                if endpoint is None:stops+=1;continue
                digest=graph_fingerprint(endpoint)
                if digest in seen:s['duplicate']=True;continue
                seen.add(digest);actions.append({'graph':endpoint,'text':s['text'],'sample_index':i})
            except Exception as exc:s['parse_error']=str(exc)
        meta.update(samples=samples,STOP_samples=stops,forced_continuation=force,scaffold_source=plans[0].source_id if plans else None)
        self.counts['generation_seconds']+=meta['seconds'];self.counts['generation_tokens']+=meta.get('generated_tokens',0)
        return actions,meta,stops>=self.cfg['samples_per_decision']/2
    def accepted(self,g,row,seed,force=True):
        tick=time.monotonic();actions,meta,stop=self.proposals(g,row,seed,force)
        event={'parent':graph_payload(g),'generation':meta,'attempts':[],'chosen':None};self.records.append(event)
        if stop and not force:event['termination']='NATIVE_STOP';return [],event
        values=[]
        for a in actions[:self.cfg['candidate_attempts_per_decision']]:
            if not self.available():event['censored']=True;break
            endpoint=a['graph'];n=len(g.part_ids)
            assert endpoint.part_ids[:n]==g.part_ids and endpoint.colors[:n]==g.colors and np.array_equal(endpoint.transforms[:n],g.transforms)
            assert edge_keys(g).issubset(edge_keys(endpoint))
            checks=[]
            for size in range(n+1,len(endpoint.part_ids)+1):
                if not self.available():event['censored']=True;break
                checks.append(self.check(subgraph(endpoint,range(size))))
                if checks[-1]['status']!='PASS':break
            passed=len(checks)==len(endpoint.part_ids)-n and all(c['status']=='PASS' for c in checks)
            status='PASS' if passed else next((c['status'] for c in checks if c['status']!='PASS'),'UNKNOWN')
            record={'endpoint':graph_payload(endpoint),'text':a['text'],'sample_index':a['sample_index'],'checks':checks,'status':status}
            event['attempts'].append(record)
            if passed:
                a['quality']=self.visual.score(endpoint,row['case']['source_id']);a['attempt_index']=len(event['attempts'])-1;values.append(a)
            if len(values)>=self.cfg['accepted_cap']:break
        self.counts['pool_seconds']+=time.monotonic()-tick
        return values,event
    def rollout(self,g,row,seed,decisions,policy='clause_greedy',ensemble=None,typed=None):
        current=g;steps=[];termination='HORIZON';sid=row['case']['source_id'];initial_quality=self.visual.score(g,sid)
        for decision in range(decisions):
            if not self.available():termination='CENSORED_BUDGET';break
            if len(current.part_ids)>=self.cfg['maximum_state_parts']:termination='STATE_CAP';break
            parent_quality=self.visual.score(current,sid)
            accepted,event=self.accepted(current,row,seed+decision,force=policy!='stage11_native');steps.append(event)
            if event.get('termination')=='NATIVE_STOP':termination='NATIVE_STOP';break
            if not accepted:
                if event.get('censored'):termination='CENSORED_BUDGET';break
                event['termination']='NO_ACCEPTED_SAMPLE';continue
            if policy=='stage11_native':scores=[a['quality']['holistic'] for a in accepted];baseline=-1
            elif policy=='clause_greedy':scores=[a['quality']['balanced'] for a in accepted];baseline=parent_quality['balanced']
            else:
                inputs=[observed_input(current,a['graph'],sid,self.visual,typed) for a in accepted]
                forecast=ensemble.forecast(inputs)
                scores=[balanced_score(np.asarray(a['quality']['clause_logits'])+f) for a,f in zip(accepted,forecast)]
                baseline=parent_quality['balanced'];event['forecast_logit_changes']=[v.tolist() for v in forecast]
            event.update(selection_scores=scores,STOP_score=baseline)
            chosen=int(np.argmax(scores))
            if scores[chosen]<=baseline:
                event['termination']='VALUE_STOP';termination='VALUE_STOP';break
            a=accepted[chosen];event['chosen']=a['attempt_index'];event['branch_receipt']=branch_receipt(current,a['graph'],len(current.part_ids))
            current=a['graph']
        complete=termination!='CENSORED_BUDGET' and not any(s.get('censored') for s in steps) and not any(a['status']=='UNKNOWN' for s in steps for a in s['attempts'])
        return {'initial_graph':graph_payload(g),'initial_quality':initial_quality,'final_graph':graph_payload(current),'final_quality':self.visual.score(current,sid),
                'steps':steps,'termination':termination,'future_label_complete':complete,'commits':sum(s['chosen'] is not None for s in steps)}

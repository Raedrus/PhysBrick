"""Score poses within the type-slot schedule of a frozen baseline."""
from pathlib import Path
import argparse
from collections import defaultdict,deque
import json,gzip
import numpy as np
from ports import Frame

def rank_family(opts,features,baseline,graph,model,budget=16):
    assert sorted(baseline)==list(range(len(opts))) and len(opts)==len(features)
    ctx=Frame(graph)
    types=[(v['f'],v['fc']) for v in opts]
    schedule=[types[i] for i in baseline]
    active=set(schedule[:budget]);groups=defaultdict(list)
    for i in baseline:groups[types[i]].append(i)
    queues={}
    for t,group in groups.items():
        if t not in active:
            queues[t]=deque(group);continue
        geom=np.stack([ctx.geometry(opts[i]) for i in group])
        x=np.column_stack((features[group][:,model['existing_columns']],geom))
        z=np.clip((x-model['mean'])/model['scale'],-6,6)
        logits=z@model['weights']+model['intercept']
        # Contact is a necessary precondition. Defer incompatible poses of this
        # same type without changing how many slots are allocated to the type.
        available=(geom[:,0]>0)&(geom[:,1]>0)
        queue=np.lexsort((np.arange(len(group)),-logits,~available))
        queues[t]=deque(group[i] for i in queue)
    result=[queues[t].popleft() for t in schedule]
    assert sorted(result)==sorted(baseline) and [types[i] for i in result]==schedule
    return result,ctx

def main():
    p=argparse.ArgumentParser()
    for n in ('model','features','queries','offers','baseline','output','trace'):p.add_argument('--'+n,required=True,type=Path)
    args=p.parse_args();model=json.loads(args.model.read_text())
    qs=json.loads(args.queries.read_text());baseline=json.loads(args.baseline.read_text());rank={}
    with np.load(args.features,allow_pickle=False) as xs,gzip.open(args.offers,'rt') as ps,gzip.open(args.trace,'wt') as ts:
        for q,s in zip(qs,ps,strict=True):
            row=json.loads(s);qid=q['id'];assert row['id']==qid and set(q)=={'id','graph','caption'}
            idx,ctx=rank_family(row['pairs'],xs[qid],baseline[qid],q['graph'],model)
            rank[qid]=idx
            entries=[dict(index=i,provenance=row['pairs'][i]['provenance'],
                          **ctx.geometry(row['pairs'][i],trace=True)) for i in idx[:16]]
            print(json.dumps(dict(id=qid,entries=entries),separators=(',',':')),file=ts)
    args.output.write_text(json.dumps(rank,separators=(',',':'))+'\n')
if __name__=='__main__':main()

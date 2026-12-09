"""Attach the exact carried support procedure to each sealed target offer before use."""
import argparse,gzip,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from bricknet.graph import _part_info
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.interface_generation import exposed_ports

def pose_id(t):
    return tuple(np.rint(np.asarray(t)[:3].ravel()*1e5).astype(int))

def geometry(a):
    return (a['p'],a['c'],pose_id(a['sw']),a['f'],a['fc'],pose_id(a['fw']))

def index(procedures):
    bank=defaultdict(list)
    for record in procedures:
        template=record['template']
        bank[tuple(template['interface'])].append((record,np.array(template['rel']),np.array(template['nextrel'])))
    return bank

def bind(g,opts,bank):
    # Preserve the original enumeration, physical dedup and stable score tie-break.
    original={}
    for n,h in sorted(exposed_ports(g)):
        host=_part_info(g.part_ids[n]);frame=g.transforms[n]@host.frames[h]
        for record,rel,nextrel in bank.get(tuple(host.conns[h][:3]),[]):
            s=record['template'];sw=frame@rel
            k=(s['p'],s['c'],pose_id(sw),s['f'],s['fc'],pose_id(sw@nextrel))
            original.setdefault(k,(record,int(n),int(h)))
    supplied={geometry(a):a for a in opts if a['mode']=='original'}
    assert original.keys()==supplied.keys()
    by_mould={};by_support={}
    for k in sorted(original,key=lambda key:-supplied[key]['placement_score']):
        by_mould.setdefault(k[:4]+k[5:],original[k])
        by_support.setdefault(k[:3],original[k])
    enriched=[]
    for a in opts:
        k=geometry(a);mode=a['mode']
        if mode=='original':record,n,h=original[k]
        elif mode=='recolour':record,n,h=by_mould[k[:4]+k[5:]]
        elif mode=='connector':record,n,h=by_support[k[:3]]
        else:raise ValueError('Unknown proposal adaptation '+mode)
        assert (a['donor'],a['n'],a['h'])==(record['context_source'],n,h)
        enriched.append(dict(a,provenance=dict(procedure_id=record['procedure_id'],
            context_source=record['context_source'],support_sources=record['support_sources'],
            branches=record['branches'],adaptation=mode,current_anchor=[n,h],
            feature_inventory_source=a.get('feature_source'))))
    return enriched

def main():
    parser=argparse.ArgumentParser()
    for k in ['queries','offers','memory','output']:parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args();memory=json.loads(args.memory.read_text())
    assert memory['schema']==1
    bank=index(memory['procedures']);qs=json.loads(args.queries.read_text());counts=Counter()
    temp=args.output.with_suffix('.partial.gz');verification={}
    with gzip.open(args.offers,'rt') as inp,gzip.open(temp,'wt',compresslevel=3) as out:
        for q,line in zip(qs,inp,strict=True):
            row=json.loads(line);assert row['id']==q['id']
            opts=bind(graph_from_payload(q['graph']),row['pairs'],bank)
            for a,b in zip(opts,row['pairs'],strict=True):
                assert all(a[k]==v for k,v in b.items()) and set(a)==set(b)|{'provenance'}
                counts[a['mode']]+=1
            verification[q['id']]=len(opts)
            print(json.dumps(dict(id=q['id'],pairs=opts),separators=(',',':')),file=out)
    temp.replace(args.output)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.with_suffix('.seal.json').write_text(json.dumps(dict(mode_counts=counts,queries=verification,
        memory_sha256=sha(args.memory),offers_sha256=sha(args.offers),queries_sha256=sha(args.queries),
        attributed_sha256=sha(args.output),source_sha256=sha(Path(__file__))),indent=2)+'\n')
if __name__=='__main__':main()

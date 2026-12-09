"""Qualify new TRAIN donors against reference geometry and nominal prefix mechanics."""
import json,lzma
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from bricknet.graph import sample_tree
from bricknet.tree import serialize_tree
from attachments import BASE,REG,FAMILY_FILE,exclusions,graphs
from controller import replay
from checked_io import save
from prepare_stage15 import InventoryIndex
from qualify import frames,identity
from procedure_bank import extract_records

def run(out):
    base=BASE/'briconstrain_20261207'
    read=lambda path:json.loads(path.read_text())
    old=read(base/'procedure_bank.json')
    known={r['group_id']:r for r in map(json.loads,FAMILY_FILE.open())}
    protected,exposed=exclusions()
    families={r['family'] for r in old['single']}
    with np.load(REG/'derived_graphs.npz') as a: arrays=dict(a)
    def inv(row):
        i=row['graph_index']
        return arrays['part_ids'][slice(*arrays['node_ptr'][i:i+2])]
    forbidden=protected|{f for f,r in known.items() if r['development_split']!='TRAIN'}
    near=InventoryIndex(inv(known[f]) for f in forbidden|families if f in known)
    pool=[r for r in read(base/'attachment_split.json')['fit'] if r['group_id'] not in forbidden|exposed|families]
    ids={r['raw_source_id'] for r in pool}; caps={}
    with lzma.open('data/raw/bricknet_release/captions_sft.jsonl.xz','rt') as stream:
        for r in map(json.loads,stream):
            if r['id'] in ids:caps.setdefault(r['id'],r['caption'])
    accepted={}; counts=Counter()
    for row,g in graphs(sorted(pool,key=lambda r:r['group_id']),arrays):
        f=row['group_id']
        assert known[f]['development_split']=='TRAIN'
        if near.near(inv(row)): counts['inventory_overlap']+=1;continue
        try: program=serialize_tree(sample_tree(g,method='bfs'))
        except (ValueError,KeyError,IndexError):counts['serialization']+=1;continue
        for rotation in frames().values():
            state,receipts=replay(program,rotation)
            if state is not None and state.depth>=2 and identity(g,state.graph) is not None:
                accepted[f]=dict(program=program,caption=caps[row['raw_source_id']],rotation=rotation,
                                 receipts=receipts,source=row['raw_source_id'])
                near.add(inv(row));break
        else:counts['no_qualified_frame']+=1
    one,linked=extract_records(accepted)
    assert accepted and linked
    save(out/'new_sources.json',accepted)
    save(out/'bank.json',dict(single=old['single']+list(one.values()),linked=old['linked']+list(linked.values()),families=len(families)+len(accepted)))
    save(out/'qualification.json',dict(pool=len(pool),excluded=counts,added=len(accepted),new_single=len(one),new_linked=len(linked)))
if __name__=='__main__':run(Path(sys.argv[1]))

"""Freeze the on-policy campaign's independent natural families and targets."""

from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path
import sys

from stage15_common import ROOT, connector, latest, read, sha
from register_operation_value import REFINEMENT, PILOT, CORRECTED, choose_graph, load_profile
from prepare_stage15 import InventoryIndex, historical_sources
from pair_future_options import bind
from future_options_discover import atomic_dump
from train_next_model_prototype import natural_episodes
from e2brick_plus.completion import caption_clauses
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.future_experience import EpisodeIndex
from bricknet import load_catalog
from bricknet.tree import i2id
import numpy as np

SPEC = ROOT/'experiments/next_model_v4/campaign.json'
V3 = ROOT/'outputs/next_model/operation_value_20261118T055203Z'


def main(run):
    run.mkdir(parents=True, exist_ok=False)
    spec=read(SPEC)
    registration=ROOT/'data/manifests/sft_registration/registration.json'
    inputs=read(registration)
    paths={name:Path(inputs[name]['path']) for name in ('source_groups','graphs','captions')}
    assert all(sha(path)==inputs[name]['sha256'] for name,path in paths.items())
    rows=[json.loads(line) for line in paths['source_groups'].read_text().splitlines()]
    by_id={row['source_id']:row for row in rows}
    excluded,groups,_,_,history=historical_sources(ROOT,rows)
    v3_registry=read(V3/'EXPERIMENT_REGISTRATION.json')
    previous=V3/'COHORT.json'
    assert sha(previous)==v3_registry['bindings'][str(previous)]
    reserved=[Path(p) for p in v3_registry['bindings'] if p.endswith(('/main_origins.json','/qualification_origins.json','/inputs/cases.json',
                         '/DEV_observed_cases.json','/inputs/train.json','/inputs/dev.json'))]
    for path in reserved:
        assert sha(path)==v3_registry['bindings'][str(path)]
    for r in [*read(previous)['cohort']['DEV'],*read(previous)['cohort']['TRAIN'],
              *(row for path in reserved for row in read(path))]:
        excluded.add(r['case']['source_id'])
        groups.add(r['case']['group_id'])
    bank=list(natural_episodes().values())
    for ep in bank:
        excluded.add(ep['source_id'])
        groups.add(ep['group_id'])
    stage15=latest('ASSETS')
    train_path=stage15/'inputs/TRAIN_sources.json'
    scaffold_path=stage15/'inputs/scaffold_bank.json'
    catalog_path=latest('CATALOG',8)/'catalog.json'
    trained=read(train_path)
    scaffold=[r for r in read(scaffold_path) if r['split']=='TRAIN' and by_id[r['source_id']]['development_split']=='TRAIN']
    prior_train={r['group_id'] for r in trained+scaffold}
    arrays={}
    with np.load(paths['graphs'],allow_pickle=False) as data:
        arrays.update({name:data[name] for name in data.files})
    def inventory(row):
        index=row['graph_index']
        return arrays['part_ids'][slice(*arrays['node_ptr'][index:index+2])]
    donor_idx=InventoryIndex(ep['inventory'] for ep in bank)
    train_idx=InventoryIndex([*(r['inventory'] for r in trained+bank),*(inventory(by_id[r['source_id']]) for r in scaffold),
                              *(r['graph']['part_ids'] for r in scaffold),
                              *(inventory(by_id[r['case']['source_id']]) for p in V3.glob('RECONSTRUCTED_63.json')
                                for r in ({'case':{'source_id':sid}} for sid in {x['source'] for x in read(p)['branches']}))])
    for r in read(previous)['cohort']['TRAIN']:
        train_idx.add(r['inventory'])
    catalog={int(r['part_id']) for r in read(catalog_path)}
    profile=load_profile()
    cohort,screening,counts,population={},{},{},{}
    key=lambda r:sha256(f"{spec['cohort_salt']}:{r['group_id']}".encode()).hexdigest()
    for split in ('TRAIN','DEV'):
        tag=split.lower()
        panel=sorted((r for r in rows if r['development_split']==split),key=key)
        population[split]=len(panel)
        cohort[split],screening[split]=[],[]
        for row in panel[:spec[f'{tag}_limit_screened']]:
            sid,family=row['source_id'],row['group_id']
            overlap=train_idx if split=='DEV' else donor_idx
            if sid in excluded or family in groups or (split=='DEV' and family in prior_train):
                status,item='PRIOR_OR_RESERVED_FAMILY',None
            elif overlap.near(inventory(row)):
                status,item='INVENTORY_NEAR_TRAIN_OR_DONOR',None
            else:
                status,item=choose_graph(row,arrays,catalog,profile,need_target=True)
            screening[split].append(dict(source_id=sid,group_id=family,status=status))
            if item is None:
                continue
            item['case']=dict(id=f'policy_v4_{sid}',source_id=sid,group_id=family,split=split)
            groups.add(family)
            cohort[split].append(item)
            if split=='TRAIN':
                train_idx.add(item['inventory'])
            if len(cohort[split])==spec[f'{tag}_families']:
                break
        counts[split]=dict(Counter(r['status'] for r in screening[split]))
    items={r['graph_index']*5:r for panel in cohort.values() for r in panel}
    with lzma.open(paths['captions'],'rt') as stream:
        for i,line in enumerate(stream):
            if i in items:
                row=items[i]
                caption=json.loads(line)['caption']
                target=row['target']
                n,p=target['site']
                part=load_catalog().id_to_name[target['part_id']]
                row['caption_index']=i
                row['release_caption']=caption
                row['clauses']=caption_clauses(caption)
                row['caption']=caption+f' Keep the stud connector {p} of observed part {i2id(n)} clear for the later {part}.'
            if not items or i>=max(items):
                break
    index=EpisodeIndex(bank,{r['case']['source_id']:r['inventory'] for r in items.values()})
    for row in items.values():
        ranked=index.candidates(graph_from_payload(row['fork']),row,spec['checks']-1)
        row['retrieval']=[dict(score=float(score),id=ep['id'],group=ep['group_id'],source=ep['source_id'])
                          for score,ep,_ in ranked]
        row['eligible_history_ids']=list(dict.fromkeys(r['id'] for r in row['retrieval'][:2]))
    atomic_dump(run/'COHORT.json',dict(cohort=cohort,screening=screening,screens=counts,population=population,
        unexamined={s:population[s]-len(screening[s]) for s in population}, protected_opened=False))
    parent=Path(read(PILOT/'registered_manifest.json')['parent'])
    files=[SPEC,registration,*paths.values(),*reserved,*map(Path,history),catalog_path,previous,train_path,scaffold_path,
        V3/'EXPERIMENT_REGISTRATION.json',V3/'operation_heads.pt',V3/'RECONSTRUCTED_63.json',REFINEMENT/'decision.pt',
        *sorted(p for p in (REFINEMENT/'native').rglob('*') if p.is_file()),CORRECTED/'CORRECTED_TRAIN_EPISODES.json',
        connector(),parent/'adapter_model.safetensors',parent/'adapter_config.json',PILOT/'inputs/protocol.json',
        PILOT/'inputs/profile.json',PILOT/'inputs/catalog_masses.json',
        ROOT/'data/models/WEIGHT_INTEGRITY_AUDIT.json',run/'COHORT.json',Path(__file__)]
    bind(run,'COHORT',files,dict(protocol=spec,protected_opened=False))
    print('Registered', {k:len(v) for k,v in cohort.items()}, counts, flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

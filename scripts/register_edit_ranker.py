"""Register a fresh natural DEV cohort for actual native edit ranking."""

from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path
import sys

from stage15_common import ROOT, latest, read, sha
from prepare_stage15 import InventoryIndex, historical_sources
from register_operation_value import choose_graph, load_profile
from train_next_model_prototype import natural_episodes
from future_options_discover import atomic_dump
from pair_future_options import bind
from bricknet import load_catalog
from bricknet.tree import i2id
from e2brick_plus.completion import caption_clauses
import numpy as np

V4=ROOT/'outputs/next_model/policy_campaign_20261118T061547Z'
LEAD=ROOT/'outputs/lead_campaign/20261118T061157Z'
SPEC=ROOT/'experiments/next_model_v5/ranker.json'


def main(run):
    run.mkdir(parents=True,exist_ok=False)
    spec=read(SPEC)
    registration=ROOT/'data/manifests/sft_registration/registration.json'
    data=read(registration)
    paths={k:Path(data[k]['path']) for k in ('graphs','source_groups','captions')}
    assert all(sha(p)==data[k]['sha256'] for k,p in paths.items())
    records=[json.loads(line) for line in paths['source_groups'].read_text().splitlines()]
    by_id={r['source_id']:r for r in records}
    excluded,groups,_,_,history=historical_sources(ROOT,records)
    v4=read(V4/'COHORT_REGISTRATION.json')['bindings']
    reserve=[Path(name) for name in v4 if name.endswith(('/DEV_observed_cases.json','/main_origins.json',
             '/qualification_origins.json','/inputs/dev.json','/inputs/train.json','/inputs/cases.json'))]
    for p in reserve:
        assert sha(p)==v4[str(p)]
    v3=next(Path(name) for name in v4 if name.endswith('/operation_value_20261118T055203Z/COHORT.json'))
    prior_v3=read(v3)['cohort']
    prior_v4=read(V4/'COHORT.json')['cohort']
    bank=list(natural_episodes().values())
    natural_baselines=[v for r in prior_v3.values() for v in r]+[v for r in prior_v4.values() for v in r]
    for row in [*(r for path in reserve for r in read(path)),*natural_baselines]:
        excluded.add(row['case']['source_id'])
        groups.add(row['case']['group_id'])
    lead_path=LEAD/'PHYSICS_COHORT.json'
    for row in read(lead_path)['rows']:
        excluded.add(row['source'])
        groups.add(row['family'])
    stage15=latest('ASSETS')
    trained_path=stage15/'inputs/TRAIN_sources.json'
    scaffold_path=stage15/'inputs/scaffold_bank.json'
    catalog_path=latest('CATALOG',8)/'catalog.json'
    trained=read(trained_path)
    scaffold=[r for r in read(scaffold_path) if r['split']=='TRAIN' and by_id[r['source_id']]['development_split']=='TRAIN']
    groups.update(r['group_id'] for r in trained+scaffold+bank)
    with np.load(paths['graphs'],allow_pickle=False) as source:
        arrays={k:source[k] for k in source.files}
    def inventory(row):
        i=row['graph_index']
        return arrays['part_ids'][slice(*arrays['node_ptr'][i:i+2])]
    index=InventoryIndex(r['inventory'] for r in trained+bank+prior_v3['TRAIN']+prior_v4['TRAIN'])
    for r in scaffold:
        index.add(r['graph']['part_ids'])
        index.add(inventory(by_id[r['source_id']]))
    catalog={int(r['part_id']) for r in read(catalog_path)}
    profile=load_profile()
    cohort,screening=[],[]
    panel=sorted((r for r in records if r['development_split']=='DEV'),
                 key=lambda r:sha256((spec['cohort_salt']+':'+r['group_id']).encode()).hexdigest())
    for r in panel[:spec['dev_screen_limit']]:
        sid,family=r['source_id'],r['group_id']
        if sid in excluded or family in groups:
            status,payload='PRIOR_OR_RESERVED_FAMILY',None
        elif index.near(inventory(r)):
            status,payload='INVENTORY_NEAR_TRAIN_OR_DONOR',None
        else:
            status,payload=choose_graph(r,arrays,catalog,profile,need_target=True)
        screening.append(dict(source_id=sid,group_id=family,status=status))
        if payload is None:
            continue
        payload['case']=dict(source_id=sid,group_id=family,split='DEV',id=f'edit_ranker_{sid}')
        groups.add(family)
        cohort.append(payload)
        if len(cohort)==spec['dev_families']:
            break
    captions={r['graph_index']*5:r for r in cohort}
    with lzma.open(paths['captions'],'rt') as stream:
        for i,line in enumerate(stream):
            if i in captions:
                row=captions[i]
                caption=json.loads(line)['caption']
                n,p=row['target']['site']
                part=load_catalog().id_to_name[row['target']['part_id']]
                row.update(caption=caption+f' Keep the stud connector {p} of observed part {i2id(n)} clear for the later {part}.',
                           release_caption=caption,clauses=caption_clauses(caption),caption_index=i)
            if not captions or i>=max(captions):
                break
    # Full-source inventory is for offline screening only. The policy wrapper builds
    # retrieval features from the observed prefix and receives no source inventory.
    assert {r['case']['group_id'] for r in cohort}.isdisjoint(r['case']['group_id'] for r in prior_v4['TRAIN'])
    atomic_dump(run/'COHORT.json',dict(DEV=cohort,screening=screening,population=len(panel),
              unexamined=len(panel)-len(screening),counts=dict(Counter(r['status'] for r in screening))))
    files=[SPEC,registration,*paths.values(),*reserve,*map(Path,history),catalog_path,trained_path,scaffold_path,
           run/'COHORT.json',v3,V4/'COHORT.json',V4/'COHORT_REGISTRATION.json',V4/'FIT.json',
           V4/'attachment_policy.pt',V4/'TRAIN_REGISTRATION.json',lead_path,
           *sorted((V4/'train').glob('*.json')),Path(__file__)]
    bind(run,'COHORT',files,dict(protocol=spec,frozen_policy=str(V4),train_families=len(prior_v4['TRAIN']),
             screening_spec='family filters from all registered prior comparison cohorts; multiset Jaccard screening',
             protected_opened=False))
    print('Registered',len(cohort),'fresh families',dict(Counter(r['status'] for r in screening)),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

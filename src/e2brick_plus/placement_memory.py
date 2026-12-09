"""Named assembly effects and read-only evaluation on a posed BrickNet prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import bricknet
import numpy as np
from bricknet.graph import _part_info
from bricknet.tree import id2i

from .dataset import graph_fingerprint
from .decisions import graph_from_payload, graph_payload
from .future_mechanics import evaluate
from .interface_generation import compose_attachment, exposed_ports
from .thesis_physics import ROOT, thesis_profile

BANK = ROOT/'data/placement_memory/records.json'
ARCHIVE = ROOT/'outputs/next_model/caption_experience_archive_20261122T094507Z/named_requirement_experience_v1/records.json'
# Authored from the four verbatim, reviewed requirements. These describe the
# effect only at the endpoint of a continuation, including the two-step case.
EFFECTS = {
    '30327': ('translucent_red_siren', 'on_top_of', 'vehicle_roof'),
    '45261': ('green_foliage', 'at_end_of', 'furniture_assembly'),
    '53512': ('u_shaped_clip', 'on_top_of', 'vertical_tower'),
    '64355': ('flat_plate_cap', 'on_top_of', 'camera_body'),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def edge_at(graph, site):
    for edge in graph.edges:
        for a,b in [('a','b'),('b','a')]:
            if (int(edge[a]),int(edge[a+'_conn'])) == site:
                return int(edge[b]), int(edge[b+'_conn']), edge
    return None


def payload_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def compile_record(record):
    source=record['source']
    component,relation,host=EFFECTS[source['source_id']]
    start=record['start']
    assert payload_hash(start['assembly'])==start['assembly_sha256']
    n=len(start['assembly']['part_ids'])
    branches={}
    for label,branch in record['continuations'].items():
        actions=[]
        before=start['assembly_sha256']
        for step in branch['steps']:
            graph=graph_from_payload(step['assembly_after'])
            assert step['before_sha256']==before and payload_hash(step['assembly_after'])==step['after_sha256']
            child=len(graph.part_ids)-1
            assert child==n+len(actions)
            native=step['native']['new_node_and_connection']
            node,line=native.strip().splitlines()
            head,family,sub,index,child_sub,child_index,_=line.split()
            parent=id2i(head)
            if family!='stud' or id2i(node.split()[0])!=child:
                raise ValueError('unsupported archive action')
            ports=_part_info(graph.part_ids[parent])
            port=ports.flat_of[sub,None,id2i(index)]
            child_port=_part_info(graph.part_ids[child]).flat_of[child_sub,None,id2i(child_index)]
            joined=edge_at(graph,(parent,port))
            if joined is None or joined[:2]!=(child,child_port):
                raise ValueError('archive action does not match observed edge')
            edge=joined[2]
            host_binding=('target_site' if parent<n else parent-n)
            if parent<n and actions:
                raise ValueError('additional external host binding required')
            actions.append(dict(host_binding=host_binding,donor_site=[parent,port],
                host_interface=list(ports.conns[port][:3]),child_part=graph.part_ids[child],
                child_color=graph.colors[child],child_port=child_port,
                child_name=bricknet.load_catalog().id_to_name[graph.part_ids[child]],
                relative_joint=dict(yaw_rad=float(edge['yaw']),flip=bool(edge['flip']),rot_rad=edge['rot'].tolist()),
                donor_before_sha256=before,donor_after_sha256=step['after_sha256'],donor_physics=step['physical_replay']))
            before=step['after_sha256']
        assert before==branch['terminal_assembly_sha256']
        branches[label]=dict(endpoint_effect=branch['requirement_status'],actions=actions)
    return dict(id=record['record_id'],source=source,requirement=record['requirement']['verbatim'],
        effect=dict(component=component,relation=relation,host=host),
        evidence=dict(start_sha256=start['assembly_sha256'],before=record['requirement']['start_status'],
                      assessment=record['assessment'],branches=branches))


def compile_bank():
    return dict(version=1,source_path=str(ARCHIVE.relative_to(ROOT)),
                source_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                records=[compile_record(r) for r in read(ARCHIVE)])


def check_current(graph, resources, profile):
    result=evaluate(graph,resources,profile)
    utilization=result.get('physics',{}).get('connector_load',{}).get('minimum_capacity_multiplier')
    return dict(status=result['status'],reason=result['reason'],input_sha256=result['input_sha256'],
                utilization=utilization)


def inspect_site(graph,site,actions,reserved,budget,resources,profile):
    work=graph
    nodes=[]
    additions=[]
    original_free=set(exposed_ports(graph))
    for i,action in enumerate(actions):
        binding=action['host_binding']
        host,port=site if binding=='target_site' else (nodes[binding],action['donor_site'][1])
        if list(_part_info(work.part_ids[host]).conns[port][:3])!=action['host_interface']:
            return dict(state='blocked',reason='host_interface_mismatch',step=i)
        joint=action['relative_joint']
        match=edge_at(work,(host,port))
        if match:
            child,child_port,edge=match
            yaw_error=(float(edge['yaw'])-joint['yaw_rad']+np.pi)%(2*np.pi)-np.pi
            if (edge['family']!='stud' or work.part_ids[child]!=action['child_part'] or
                work.colors[child]!=action['child_color'] or child_port!=action['child_port'] or
                abs(yaw_error)>1e-5 or child in nodes or child==site[0]):
                return dict(state='blocked',reason='occupied_by_other_placement',step=i)
            nodes.append(child)
            continue
        if len(additions)>=budget:
            return dict(state='blocked',reason='remaining_part_budget',step=i)
        if (host,port) in reserved:
            return dict(state='blocked',reason='reserved_site',step=i)
        try:
            candidate,_=compose_attachment(work,host,port,action['child_part'],action['child_port'],
                action['child_color'],(joint['yaw_rad'],joint['flip'],joint['rot_rad']))
        except ValueError as exc:
            return dict(state='blocked',reason='composition_failed',detail=str(exc),step=i)
        free=set(exposed_ports(candidate))
        lost=reserved & (original_free-free)
        if lost:
            return dict(state='blocked',reason='reserved_site_consumed',sites=sorted(lost),step=i)
        receipt=check_current(candidate,resources,profile)
        if receipt['status']!='PASS':
            unknown=receipt['status']=='UNKNOWN' or (receipt['status']=='NOT_RUN' and receipt['reason']!='collision_not_pass')
            return dict(state='unresolved' if unknown else 'blocked',reason=receipt['reason'],step=i,checker=receipt)
        nodes.append(len(work.part_ids))
        additions.append(dict(action=i,host_site=[host,port],child_node=nodes[-1],checker=receipt))
        work=candidate
    if not additions:
        return dict(state='already_installed',new_parts=0,nodes=nodes)
    return dict(state='feasible_candidate',predicted_effect='named relation at bound site',new_parts=len(additions),
                already_installed_steps=len(actions)-len(additions),steps=additions,
                consumed_existing_sites=sorted(original_free-set(exposed_ports(work))),
                proposed_graph=graph_payload(work))


def assess(bank,graph,query,resources=None,profile=None,*,caption_score=False):
    """Assess one structured caption requirement. All mappings are prefix-specific."""
    if bank['version']!=1:
        raise ValueError('unsupported memory version')
    prefix=graph_fingerprint(graph)
    requirement=query.get('requirement',query['caption'])
    result=dict(prefix_sha256=prefix,requirement=requirement,matches=[])
    if query['prefix_sha256']!=prefix:
        return dict(result,state='stale_grounding')
    if not requirement.strip() or requirement not in query['caption']:
        raise ValueError('requirement must quote the current caption')
    status=query.get('status','unknown')
    if status not in ('met','missing','unknown'):
        raise ValueError('invalid requirement status')
    if status=='met':
        return dict(result,state='already_met')
    procedures=[]
    if 'procedures' in query:
        # A structural shortlist may reuse any archived branch irrespective of
        # the meaning it was assigned in the donor caption.
        index={r['id']:r for r in bank['records']}
        for item in query['procedures']:
            record=index[item['record']]
            label=item['branch']
            procedures.append((record,label,record['evidence']['branches'][label]))
    else:
        if status=='unknown':
            return dict(result,state='unresolved_requirement')
        effect=query['effect']
        if set(effect)!= {'component','relation','host'} or not all(effect.values()):
            return dict(result,state='unresolved_effect')
        records=[r for r in bank['records'] if r['effect']==effect]
        if not records:return dict(result,state='no_matching_effect')
        procedures=[(r,label,b) for r in records for label,b in r['evidence']['branches'].items()
                    if b['endpoint_effect']=='met']
    if not procedures:return dict(result,state='no_observed_procedure')
    sites=[tuple(s) for s in query['sites']]
    if not sites or graph.transforms is None:return dict(result,state='awaiting_grounded_site')
    reserved=set(map(tuple,query.get('reserved_sites',[])))
    for site in [*sites,*reserved]:
        if len(site)!=2 or not all(type(i) is int for i in site):
            raise ValueError('site must contain integer node and flat connector indices')
        n,p=site
        if not (0<=n<len(graph.part_ids) and 0<=p<len(_part_info(graph.part_ids[n]).conns)):
            raise ValueError('site outside current graph')
    budget=query['remaining_parts']
    if type(budget) is not int or budget<0:raise ValueError('invalid remaining part budget')
    resources=resources or ROOT/'data/resources'
    profile={**(thesis_profile() if profile is None else profile),'ground_seating_mode':'maintain_world_floor'}
    before=check_current(graph,resources,profile)
    if before['status']!='PASS':return dict(result,state='prefix_not_verified',checker=before)
    result['current_physics']=before
    for record,label,branch in procedures:
        for site in dict.fromkeys(sites):
            report=inspect_site(graph,site,branch['actions'],reserved,budget,resources,profile)
            if report['state']=='feasible_candidate' and 'procedures' in query:
                report.pop('predicted_effect',None)
            result['matches'].append(dict(record=record['id'],branch=label,site=list(site),**report))
    states={m['state'] for m in result['matches']}
    # An exact installed realization at any equivalent target site removes the need to add another.
    priority=('feasible_candidate','already_installed') if 'procedures' in query else ('already_installed','feasible_candidate')
    for state in (*priority,'unresolved','blocked'):
        if state in states:
            result['state']=state
            if caption_score and state=='feasible_candidate':
                from .bricknet_caption_eval import attach_caption_scores
                return attach_caption_scores(result,graph,query['caption'],resources)
            return result
    return dict(result,state='no_observed_procedure')


def main():
    os.environ.setdefault('BRICKNET_DATA',str(ROOT/'data/resources'))
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='action',required=True)
    cmd.add_parser('compile')
    query=cmd.add_parser('assess')
    query.add_argument('graph',type=Path)
    query.add_argument('query',type=Path)
    query.add_argument('--caption-score',action='store_true',help='Score feasible continuations with BrickNet SigLIP 2.')
    args=parser.parse_args()
    if args.action=='compile':
        data=compile_bank()
        BANK.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    else:
        report=assess(read(BANK),graph_from_payload(read(args.graph)),read(args.query),caption_score=args.caption_score)
        print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

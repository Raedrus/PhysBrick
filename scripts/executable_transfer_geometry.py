"""Exhaustive visible reference search and exact native rebinding for v7."""
from dataclasses import replace
from time import monotonic

import numpy as np
from bricknet import load_catalog
from bricknet.core import Part, Tree
from bricknet.graph import _part_info, _tree_edge_row
from bricknet.tree import parse_edge, serialize_tree

from experience_transfer_geometry import query_state, reference_match, site_role, typed
from next_model_refinement_cases import RESOURCES
from e2brick_plus.decisions import graph_from_payload, subgraph
from e2brick_plus.future_experience import shared_inventory
from e2brick_plus.interface_generation import exposed_ports
from e2brick_plus.next_model import realize_candidate
from e2brick_plus.prefix_program import node_line


def select(visible, donors):
    started = monotonic()
    graph, protected, anchor = query_state(visible)
    goal = anchor.site
    records, choices = [], []
    if goal is not None:
        case = visible['case']
        goal_open = goal in exposed_ports(graph)
        cached_roles = {}
        for donor in donors:
            ident = donor['id']
            reason = None
            cut = donor['repair_cut']
            if donor['source_id'] == case['source_id'] or donor['group_id'] == case['group_id']:
                reason = 'SAME_SOURCE_OR_FAMILY'
            elif max(shared_inventory(graph.part_ids, donor[name])
                     for name in ('inventory','observed_inventory')) >= .8:
                reason = 'NEAR_DUPLICATE'
            elif tuple(donor['goal_role']['type']) != typed(graph,goal):
                reason = 'GOAL_TYPE'
            elif cut not in (0,1) or cut > len(graph.part_ids)-protected or goal[0] >= len(graph.part_ids)-cut:
                reason = 'CUT_NOT_ADMISSIBLE'
            if reason:
                records.append(dict(donor=ident, status=reason))
                continue
            if cut not in cached_roles:
                base = subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
                cached_roles[cut] = [site_role(base,s,goal,protected) for s in exposed_ports(base) if s!=goal]
            candidates = cached_roles[cut]
            role = donor['repair_role']
            result = reference_match(role,candidates)
            point = result['site']
            foil = None
            if point is not None:
                def order(other):
                    return (other['on_anchor']!=role['on_anchor'], other['protected']!=role['protected'],
                            np.linalg.norm(np.asarray(other['offset'])-role['offset']), other['site'])
                foil = min((x for x in candidates if x['site']!=point and x['type']==role['type']),
                           key=order,default=None)
            entry = dict(donor=ident,status=result['status'],cut=cut,site=point,
                         equivalent=result['equivalent'],wrong=None if foil is None else foil['site'])
            records.append(entry)
            if point is not None:
                prior=donor['goal_role']
                choices.append(((foil is None, prior['open']!=goal_open,
                                  prior['part_id']!=graph.part_ids[goal[0]], ident),entry))
    choice = min(choices, default=(None,None))[1]
    return dict(grounding=anchor.status,goal_site=goal,all_donors=records,selected=choice,
                matches=len(choices),with_wrong=sum(x['wrong'] is not None for _,x in choices),
                search_seconds=monotonic()-started)


def payload(record):
    """Decode the donor's exact first node and edge on its original generation base."""
    graph=graph_from_payload(record.get('post_obstruction_graph') or record['parent_graph'])
    cut=record['repair_cut']
    base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
    repair=record['repair_program']
    protected=len(record['protected_graph']['part_ids'])
    candidate=realize_candidate(graph,repair,cut,protected,RESOURCES)
    add=len(base.part_ids)
    pid,color=candidate.endpoint.part_ids[add],candidate.endpoint.colors[add]
    parts=[Part(p,c) for p,c in zip(base.part_ids,base.colors)]
    edge=parse_edge(repair.splitlines()[1],parts,pid,load_catalog())
    row=_tree_edge_row(edge,edge.parent,add,parts[edge.parent].part_id,pid)
    a,b,ac,bc,family,*_=row
    site,child_port=((a,ac),bc) if b==add else ((b,bc),ac)
    assert site==tuple(record['repair_role']['site'])==candidate.site
    return dict(pid=pid,color=color,edge=edge,parent_type=typed(base,site),
                child_port=child_port,family=family,donor_parts=len(candidate.boundaries))


def compile_candidate(graph, protected, site, cut, data):
    """Render a native pair, round-trip its exact typed edge, and keep the prefix byte-equivalent."""
    site=tuple(site)
    if cut not in (0,1) or cut>len(graph.part_ids)-protected:
        raise ValueError('requested cut would touch protected bodies')
    base=subgraph(graph,range(len(graph.part_ids)-cut)) if cut else graph
    if site not in exposed_ports(base) or typed(base,site)!=data['parent_type']:
        raise ValueError('occupied or incompatible destination')
    parent,port=site
    info=_part_info(base.part_ids[parent]).conns[port]
    n=len(base.part_ids)
    encoded=replace(data['edge'],parent=parent,child=n,parent_conn=info[3])
    catalog=load_catalog()
    tree=Tree((Part(base.part_ids[parent],15),Part(data['pid'],15)),(encoded,))
    line=serialize_tree(tree,catalog).splitlines()[-1]
    program=f"{node_line(data['pid'],data['color'],n)}\n{line}\nEND\n"
    result=realize_candidate(graph,program,cut,protected,RESOURCES)
    pairing={site,(n,data['child_port'])}
    direct=[e for e in result.endpoint.edges if str(e['family'])==data['family'] and
            {(int(e['a']),int(e['a_conn'])),(int(e['b']),int(e['b_conn']))}==pairing]
    if result.site!=site or len(direct)!=1 or len(result.boundaries)!=1:
        raise ValueError('native round trip did not realize exact donor pairing')
    if (result.endpoint.part_ids[n]!=data['pid'] or result.endpoint.colors[n]!=data['color']
            or not np.array_equal(result.endpoint.transforms[:n],base.transforms)):
        raise ValueError('native round trip changed payload or retained poses')
    return result


def query_cut(graph, protected, goal):
    if goal is None or len(graph.part_ids)<=protected or goal in exposed_ports(graph):
        return 0
    base=subgraph(graph,range(len(graph.part_ids)-1))
    return int(goal in exposed_ports(base))

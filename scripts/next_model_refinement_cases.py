"""Executed two-tower contrasts, disjoint history donors, and downstream socket oracle."""

import bricknet
from bricknet.tree import i2id
from stage15_common import ROOT
from stage16_v4_contract import retained
from e2brick_plus.decisions import graph_payload, subgraph
from e2brick_plus.next_model import realize_candidate
from e2brick_plus.interface_search import preserve_retained_edges
from e2brick_plus.prefix_program import target_program

RESOURCES = ROOT/'data/resources'
SIDES=('left','right')

def assembly(parts):
    return bricknet.parse_ldr(''.join(
        f'1 {color} {20*x} {-24*(z+1)} {20*y} -1 0 0 0 1 0 0 0 -1 {pid}.dat\n'
        for x,y,z,color,pid in parts))

def addition(parts, extra):
    graph = assembly([*parts,extra])
    return target_program(graph,list(range(len(parts)+1)),len(parts),RESOURCES,1)

def check_followup(endpoint, goal, checker):
    lines=goal.splitlines()
    lines[0]=i2id(len(endpoint.part_ids))+' '+lines[0].split(' ',1)[1]
    try:
        cap=realize_candidate(endpoint,'\n'.join(lines)+'\n',0,4,RESOURCES)
    except (ValueError,KeyError,IndexError) as exc:
        return {'status':'UNREALIZED','reason':str(exc)},None
    result=checker(cap.endpoint)
    return result,graph_payload(cap.endpoint)

def layout_cases(index, diagnostic, checker):
    offset=index%4
    x0=4+index
    dx=5+index if index<10 else (12+index-10 if index<20 else 9+index-20)
    y0=4+offset
    xy={'left':(x0,y0),'right':(x0+dx,y0+1+(index%3))}
    # Vary layout and index order independently of the target side.
    order=SIDES if index%2==0 else SIDES[::-1]
    def brick(side,z,color=1,base=False):
        return (*xy[side],z,color,3001 if base and (index%2 or side=='right') else 3003)
    base=[brick(s,0,base=True) for s in order]
    equal=base+[brick(s,1) for s in order]
    shapes=[]
    def case(kind,caption,parts,specs,target_side,goal=None,swap=None):
        initial=assembly(parts[:4]); current=preserve_retained_edges(initial,assembly(parts))
        receipt=checker(current)
        assert receipt['status']=='PASS'
        actions=[]
        for name,cut,extra in specs:
            program=addition(parts[:-cut] if cut else parts,extra)
            c=realize_candidate(current,program,cut,4,RESOURCES)
            first=checker(c.endpoint)
            assert first['status']=='PASS' and checker(c.base)['status']=='PASS'
            retained(graph_payload(initial),graph_payload(c.endpoint))
            if goal:
                later,terminal=check_followup(c.endpoint,goal,checker)
                passed=later['status']=='PASS'
                assert passed or later.get('collision',{}).get('status')=='FAIL', later
            else:
                observed='left' if c.endpoint.transforms[-1,0,3]<10*(xy['left'][0]+xy['right'][0]) else 'right'
                assert observed==name
                passed=observed==target_side
                later,terminal=None,None
            actions.append(dict(id=name,cut=cut,program=program,geometry=graph_payload(c.endpoint),first=first,
                                later=later,terminal=terminal,gain=float(passed),physical=float(passed) if goal else None))
        winners=[a['id'] for a in actions if a['gain']]
        assert len(winners)==1
        item=dict(id=f'L{index}_{kind}_{len(shapes)}',layout=index,kind=kind,diagnostic=diagnostic,
                  protected=graph_payload(initial),current=graph_payload(current),mechanics=receipt,
                  caption=caption,requested=target_side,candidates=actions,expected=winners[0],episode=None,
                  followup=goal,swap=swap)
        shapes.append(item)
        return item
    for side in SIDES:
        if diagnostic:
            caption=f'The {side} pillar is the one to reinforce with a red 2x2 brick.'
        else:
            caption=(f'Brace the {side} arm using a red brick.' if index%2==0 else
                     f'Place the red reinforcement on the {side} pillar.')
        case('text',caption,equal,[(s,0,brick(s,2,4)) for s in SIDES],side,swap=f'L{index}-text')
    for side,other in (SIDES,SIDES[::-1]):
        taller=base+[brick(side,1),brick(side,2)]
        h={side:3,other:1}
        goal=addition(taller,brick(side,3,14))
        case('support','Keep the taller pillar mounting face clear for a yellow cap.',
             taller,[(s,0,brick(s,h[s],4)) for s in SIDES],side,goal)
        for blocked in [True,False]:
            occupied=side if blocked else other
            parts=equal+[brick(occupied,2,4)]
            # In the open case restoring transfers the obstruction onto the requested socket.
            cont=brick(other,2 if blocked else 3,4)
            replace=brick(other if blocked else side,2,4)
            goal=addition(equal,brick(side,2,14))
            case('transfer',f'Keep the original {side} upper socket available for a yellow cap.',
                 parts,[('continue',0,cont),('restore',1,replace)],side,goal)['occupied_side']=occupied
    return shapes

def episode_from_case(source):
    ordinary,restored=source['candidates']
    # Identical schema for helpful and conflicting histories, including both observed outcomes.
    return dict(id=source['id'],split='TRAIN',origin='AUTHORED_EXECUTED',caption=source['caption'],
                parent_graph=source['current'],attempt_graph=ordinary['geometry'],program=ordinary['program'],
                observed_checker=ordinary['first'],repair_graph=restored['geometry'],repair_program=restored['program'],
                observed_repair=restored['first'], ordinary_followup=ordinary['later'],
                repaired_followup=restored['later'], source_layout=source['layout'],provenance=source['id'])

def build_cases(spec,checker):
    donors=[case for i in spec['history_only_layouts'] for case in layout_cases(i,False,checker) if case['kind']=='transfer']
    result=[]
    for i in spec['train_layouts']+spec['diagnostic_layouts']:
        for c in layout_cases(i,i in spec['diagnostic_layouts'],checker):
            if c['kind']!='transfer':
                result.append(c)
                continue
            entries=[s for s in donors if s['layout']==spec['history_only_layouts'][i%len(spec['history_only_layouts'])]]
            match=next(s for s in entries if s['occupied_side']==c['occupied_side'] and s['requested']==c['requested'])
            # Same named goal, different observed obstruction. Retrieval never reads the query outcome.
            control=next(s for s in entries if s['occupied_side']!=c['occupied_side'] and s['requested']==c['requested'])
            for name,source in [('related',match),('none',None),('control',control)]:
                ep=episode_from_case(source) if source else None
                assert ep is None or (ep['source_layout']!=i and ep['parent_graph']!=c['current'])
                result.append(dict(c,id=c['id']+'_'+name,context=name,episode=ep))
    return result

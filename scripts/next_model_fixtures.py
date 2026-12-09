"""Authored TRAIN and diagnostic native forks in one explicit world frame."""
from pathlib import Path
import sys

from stage15_common import ROOT, read
from collect_next_model_prototype import PILOT
from future_options_discover import atomic_dump, state_profile
from e2brick_plus.decisions import graph_payload
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.interface_search import preserve_retained_edges
from e2brick_plus.next_model import realize_candidate
from e2brick_plus.prefix_program import target_program
from bricknet.tree import i2id

RESOURCES = ROOT/'data/resources'


def lattice(parts):
    import bricknet
    # 3003 is the native 2x2 brick. Grid z is up; BrickNet world Y is down.
    lines = [f'1 {color} {20*(x+1)} {-24*(z+1)} {20*(y+1)} -1 0 0 0 1 0 0 0 -1 3003.dat\n'
             for x,y,z,color in parts]
    return bricknet.parse_ldr(''.join(lines))


def native(parts, extra):
    graph = lattice([*parts,extra])
    return target_program(graph,list(range(len(graph.part_ids))),len(parts),RESOURCES,1)


def fixture(offset, test=False):
    tag = f'fixture_{offset}'
    x = {'left':offset+3,'right':offset+10}
    profile = state_profile(PILOT,read(PILOT/'inputs/protocol.json'))
    cases = []
    checker = lambda g: evaluate(g,RESOURCES,profile)

    def block(side, z, color=1):
        return x[side],5,z,color

    def variant(kind, parts, heights, caption, requested, expected, episode=None, repair=False):
        protected = lattice(parts[:4])
        current = preserve_retained_edges(protected,lattice(parts))
        checked = checker(current)
        assert checked['status']=='PASS',checked['reason']
        tests = []
        for side in (('continue','restore') if repair else ('left','right')):
            c = int(side=='restore')
            side_of_addition = ('right' if requested=='left' else 'left') if repair else side
            base = parts[:-c] if c else parts
            program = native(base,block(side_of_addition,heights[side_of_addition],4))
            candidate = realize_candidate(current,program,c,4,RESOURCES)
            first = checker(candidate.endpoint)
            assert first['status']=='PASS',first['reason']
            cap, endpoint = None, None
            if kind=='text':
                # The left/right reference is measured directly from the
                # realized brick pose, with lower world X denoting left.
                midpoint = (x['left']+x['right']+2)*10.
                placed_side = 'left' if candidate.endpoint.transforms[-1,0,3] < midpoint else 'right'
                assert placed_side==side and candidate.endpoint.colors[-1]==4
                correct = placed_side==requested
                late = {'status':'NOT_RUN','reason':'no_followup_requested'}
            else:
                # Use the original pillar frame even if the earlier action
                # now occupies that exact socket.
                target = native(parts[:4],block(requested,heights[requested],14)).splitlines()
                target[0] = i2id(len(candidate.endpoint.part_ids))+target[0][len(i2id(4)):]
                cap = '\n'.join(target)+'\n'
                try:
                    terminal = realize_candidate(candidate.endpoint,cap,0,4,RESOURCES)
                    late = checker(terminal.endpoint)
                    endpoint = graph_payload(terminal.endpoint)
                except ValueError as exc:
                    late = {'status':'NOT_RUN','reason':str(exc),'collision':{'status':'NOT_RUN'}}
                correct = late['status']=='PASS'
            if kind!='text':
                assert correct == (side==expected),(kind,side,late)
            if c:
                assert checker(candidate.base)['status']=='PASS'
            tests.append({'id':side,'program':program,'cut':c,'geometry':graph_payload(candidate.endpoint),
                          'site':candidate.site,'first':first,'later_program':cap,'later':late,'terminal':endpoint,
                          'gain':float(correct),'physical':1 if kind=='text' else (
                              1 if late['status']=='PASS' else 0 if late['status']=='FAIL'
                              or late.get('collision',{}).get('status')=='FAIL' else None)})
        cases.append({'id':f'{tag}_{kind}_{requested}_{len(cases)}','kind':kind,'diagnostic':test,
                      'caption':caption,'episode':episode,'expected':expected,'requested':requested,
                      'frame':{'left_tower_x_ldu':20*(x['left']+1),'right_tower_x_ldu':20*(x['right']+1),
                               'convention':'lower world X is left; world +Y points down'},
                      'protected':graph_payload(protected),'current':graph_payload(current),
                      'mechanics':checked,'candidates':tests})
        return cases[-1]

    equal = [block('left',0),block('right',0),block('left',1),block('right',1)]
    h = {'left':2,'right':2}
    for arm in ('left','right'):
        variant('text',equal,h,f'Brace the {arm} arm with a red 2x2 brick.',
                arm,arm)
    for tall, short in (('left','right'),('right','left')):
        unequal = [block('left',0),block('right',0),block(tall,1),block(tall,2)]
        variant('support',unequal,{tall:3,short:1},
                'Reinforce a pillar. Leave the taller original top mounting face clear for the yellow cap.',
                tall,short)
    for arm, other in (('left','right'),('right','left')):
        installed = [*equal,block(arm,2,4)]
        caption = 'Use the prior socket incident to make space for the follow-up yellow cap.'
        # Obtain the episode through the actual failed ordinary check and checked recovery.
        case = variant('episode',installed,h,caption,arm,'restore',repair=True)
        failed, repaired = case['candidates']
        episode = {'id':f'{tag}_past_{arm}','split':'TRAIN','origin':'AUTHORED_EXECUTED',
                   'caption':f'The yellow cap needed the original {arm} upper socket.',
                   'parent_graph':case['current'],'attempt_graph':failed['terminal'] or failed['geometry'],
                   'program':failed['later_program'],'observed_checker':{
                       'status':failed['later']['status'],'reason':failed['later']['reason']},
                   'repair_graph':repaired['terminal'],'repair_program':repaired['program'],
                   'observed_repair':{'status':repaired['later']['status'],'reason':repaired['later']['reason']},
                   'provenance':case['id']}
        # When the original socket is usable the obvious ordinary branch wins.
        # Both histories have observed provenance, and only the related incident
        # mentions the follow-up socket required in the confusing query.
        case['episode'] = episode
        other_case = next(c for c in cases if c['kind']=='support' and c['requested']==other)
        other_bad = next(c for c in other_case['candidates'] if c['id']==other)
        irrelevant = {'id':episode['id']+'_other_topic','split':'TRAIN','origin':'AUTHORED_EXECUTED',
                      'caption':'A height-based cap clearance check on a different pillar layout.',
                      'parent_graph':other_case['current'],'attempt_graph':other_bad['terminal'] or other_bad['geometry'],
                      'program':other_bad['later_program'],
                      'observed_checker':{'status':other_bad['later']['status'],'reason':other_bad['later']['reason']},
                      'provenance':other_case['id']}
        case['irrelevant'] = irrelevant
        # Teach no-episode and unrelated contexts an explicit neutral reference.
        case['absent_targets'] = [.5,.5]
        case['utility_target'] = repaired['gain']-failed['gain']
        case['authored_utility_policy'] = 'Related prior socket failure chooses the already executed repair. No cue chooses ordinary continuation.'
    return cases


def main(path):
    examples = [c for offset in (0,2,4,6,8) for c in fixture(offset,test=offset==8)]
    atomic_dump(path,examples)
    print('AUTHORED',len(examples),'verified first actions',sum(len(r['candidates']) for r in examples),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())

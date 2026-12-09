"""Independent closed-form reference cases for Stage 2 qualification."""
from dataclasses import replace
import numpy as np
from .physics import Body, BodyContact, GroundContact, Joint

IDENTITY = ((1.,0,0),(0,1.,0),(0,0,1.))


def ground(body=0, half_width=.03):
    return [GroundContact(body,(x,y,0.)) for x in [-half_width,half_width] for y in [-half_width,half_width]]


def cantilever(*, child_mass=.005, lever=.02, moment_cap=.001, force_cap=.2):
    b = [Body(.010,(0.,0.,.01)),Body(child_mass,(lever,0.,.03))]
    cap = [force_cap]*3+[moment_cap]*3
    j = Joint(0,1,(0.,0.,.02),IDENTITY,tuple(-x for x in cap),tuple(cap))
    u = max(child_mass*9.81/force_cap,child_mass*9.81*abs(lever)/moment_cap)
    return {'bodies':b,'joints':[j],'contacts':ground()},u


def qualification_cases():
    cases = []
    def add(name, model, expected, reference, utilization=None, **options):
        cases.append({'name':name,'model':model,'expected_status':expected,
                      'reference':reference,'expected_utilization':utilization,'options':options})
    base = {'bodies':[Body(.010,(0.,0.,.01))],'joints':[],'contacts':ground()}
    add('supported_inside_polygon',base,'PASS','COM projection lies strictly inside support square.',0.)
    add('tipping_outside_polygon',{**base,'bodies':[Body(.010,(.04,0.,.01))]},'FAIL','COM x=.04 m exceeds support half-width .03 m.')
    add('marginal_support_edge',{**base,'bodies':[Body(.010,(.03,0.,.01))]},'PASS','COM lies exactly on support edge: feasible, not a restoring-stability claim.',0.)
    add('no_ground_no_hidden_anchor',{**base,'contacts':[]},'FAIL','Internal wrenches cannot balance net gravity.')
    for moment in [.00025,.0005,.001,.002,.004]:
        model,u = cantilever(moment_cap=moment)
        add(f'cantilever_moment_{moment:g}',model,'PASS' if u<=1 else 'FAIL',
            'Cut-body equilibrium: u=max(mg/Fcap, mg*lever/Tcap).',u)
    for factor in [.25,1.,4.]:
        model,u = cantilever(child_mass=.005*factor)
        add(f'cantilever_mass_factor_{factor:g}',model,'PASS' if u<=1 else 'FAIL','Required cut wrench is linear in child mass.',u)
    model,u = cantilever(moment_cap=.005*9.81*.02)
    add('exact_capacity_boundary',model,'PASS','Required bending moment equals its declared capacity.',u)
    for force in [.02,.08]:
        add(f'ground_friction_{force:g}',base,'PASS' if force<=.5*.010*9.81 else 'FAIL',
            'Horizontal force must not exceed mu*mg; support polygon is wide enough.',
            external_forces=[[force,0,0]])
    model,_ = cantilever()
    add('missing_mass',{**model,'bodies':[model['bodies'][0],Body(None,(.02,0.,.03))]},'UNKNOWN','Missing mass cannot establish gravity loads.')
    add('missing_com',{**model,'bodies':[model['bodies'][0],Body(.005,None)]},'UNKNOWN','Missing COM cannot establish gravity moments.')
    add('missing_strength',{**model,'joints':[replace(model['joints'][0],lower=None,upper=None)]},'UNKNOWN','Unknown connector capacity is not infinite strength.')
    add('unsupported_hinge',{**model,'joints':[replace(model['joints'][0],kind='hinge')]},'UNKNOWN','Hinge mechanics are outside this rigid-stud profile.')
    add('zero_solver_budget',model,'UNKNOWN','No available solver time; not a physical failure.',time_limit_s=0)
    j = model['joints'][0]
    lo,hi = list(j.lower),list(j.upper);lo[4]=hi[4]=0.
    add('forbidden_bending_reaction',{**model,'joints':[replace(j,lower=tuple(lo),upper=tuple(hi))]},'FAIL','Nonzero cantilever moment cannot pass a zero bending limit.')
    translated = {**model,'bodies':[replace(b,com_m=tuple(np.asarray(b.com_m)+[1.3,-.7,0])) for b in model['bodies']],
        'joints':[replace(j,point_m=tuple(np.asarray(j.point_m)+[1.3,-.7,0]))],
        'contacts':[replace(c,point_m=tuple(np.asarray(c.point_m)+[1.3,-.7,0])) for c in model['contacts']]}
    _,u = cantilever()
    add('world_translation_invariance',translated,'PASS','A common horizontal translation cannot change cut loads.',u)
    R = ((0.,0,1.),(0,1.,0),(-1.,0,0))
    rotated = replace(j,frame=R,lower=(-.01,-.2,-.2,-.001,-.001,-.001),upper=(.01,.2,.2,.001,.001,.001))
    add('local_wrench_frame_rotation',{**model,'joints':[rotated]},'FAIL','Rotation puts gravity reaction on the .01 N local axis.',.005*9.81/.01)
    for cap in [.02,.04]:
        bodies = [Body(.010,(0,0,.01)),Body(.005,(0,0,.03))]
        joints = [Joint(0,1,(x,0,.02),IDENTITY,(-cap,)*3+(0.,)*3,(cap,)*3+(0.,)*3) for x in [-.01,.01]]
        u=.005*9.81/(2*cap)
        add(f'parallel_connector_sharing_{cap:g}',{'bodies':bodies,'joints':joints,'contacts':ground()},
            'PASS' if u<=1 else 'FAIL','Symmetric connectors each carry half the child weight.',u)
    bodies = [Body(.010,(0,0,.01)),Body(.005,(0,0,.03))]
    surfaces=[BodyContact(1,0,(x,y,.02),IDENTITY) for x in [-.01,.01] for y in [-.01,.01]]
    add('unbonded_contact_stack',{'bodies':bodies,'joints':[],'contacts':ground(),'body_contacts':surfaces},'PASS',
        'Unilateral interbody contacts transmit child weight to ground; no weld is needed.',0.)
    add('disconnected_floating_child',{'bodies':bodies,'joints':[],'contacts':ground()},'FAIL',
        'Ground support of the base cannot support an unconnected floating child.')
    return cases

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from e2brick_plus.physics import BodyContact, verify_equilibrium
from e2brick_plus.physics_fixtures import cantilever, qualification_cases
from e2brick_plus.physics_bricknet import LDRAW_TO_SI,LDU_M,support_vertices


@pytest.mark.parametrize('case',qualification_cases(),ids=lambda c:c['name'])
def test_analytical_qualification(case):
    result=verify_equilibrium(**case['model'],**case['options'])
    assert result['status']==case['expected_status'], result
    if case['expected_utilization'] is not None:
        assert result['connector_load']['minimum_capacity_multiplier']==pytest.approx(case['expected_utilization'],abs=1e-6,rel=1e-6)
    if 'witness' in result:
        assert result['witness']['force_residual_n']<=1e-7
        assert result['witness']['torque_residual_nm']<=1e-9


def test_ldraw_up_axis_and_declared_scale():
    np.testing.assert_allclose(LDRAW_TO_SI@np.array([0,-20,0])*LDU_M,[0,0,.008])
    assert np.linalg.det(LDRAW_TO_SI)==pytest.approx(1.)


def test_support_uses_actual_low_vertices_not_bbox_corners():
    points=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,1.]])
    supports=support_vertices(points,1e-8)
    assert len(supports)==3 and not any(np.allclose(p,[1,1,0]) for p in supports)


def test_solver_timeout_is_unknown(monkeypatch):
    import e2brick_plus.physics as module
    monkeypatch.setattr(module,'linprog',lambda *a,**k:SimpleNamespace(status=1,message='Time limit reached'))
    model,_=cantilever()
    result=verify_equilibrium(**model)
    assert result['status']=='UNKNOWN' and result['equilibrium']['solver_status']==1


def test_bad_equilibrium_witness_cannot_pass(monkeypatch):
    import e2brick_plus.physics as module
    original=module.linprog
    count=0
    def corrupted(*args,**kwargs):
        nonlocal count
        result=original(*args,**kwargs);count+=1
        if count==2: result.x[0]+=1.
        return result
    monkeypatch.setattr(module,'linprog',corrupted)
    model,_=cantilever()
    result=verify_equilibrium(**model)
    assert result['status']=='UNKNOWN' and result['reason']=='witness_residual_exceeds_tolerance'


def test_unilateral_body_contact_cannot_pull_floating_body_down():
    model,_=cantilever()
    # Reverse the normal on an otherwise resting child: it cannot supply its upward support.
    wrong=BodyContact(1,0,(0,0,.02),((1.,0,0),(0,-1.,0),(0,0,-1.)))
    result=verify_equilibrium(**{**model,'joints':[],'body_contacts':[wrong]})
    assert result['status']=='FAIL'


def test_no_ground_certificate_accounts_for_applied_lift():
    model,_=cantilever()
    model['contacts']=[]
    result=verify_equilibrium(**model,external_forces=[[0,0,b.mass_kg*9.81] for b in model['bodies']])
    assert result['status']=='UNKNOWN'
    assert result['reason']=='balanced_external_loading_without_ground_not_qualified'


@pytest.mark.parametrize('factor',[1e-3,.5,2.,1e3])
def test_capacity_multiplier_scales_with_uniform_mass(factor):
    model,u=cantilever()
    model['bodies']=[replace(b,mass_kg=b.mass_kg*factor) for b in model['bodies']]
    result=verify_equilibrium(**model)
    assert result['connector_load']['minimum_capacity_multiplier']==pytest.approx(u*factor,rel=1e-6)

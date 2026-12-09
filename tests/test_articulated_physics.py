from dataclasses import replace

import numpy as np
import pytest

from e2brick_plus.articulated_physics import reaction_mask, verify_articulated_equilibrium
from e2brick_plus.physics import Body, Joint, verify_equilibrium
from e2brick_plus.physics_fixtures import IDENTITY, ground, cantilever


def fixture(kind, lever=(.02, 0), force=.2, moment=.002, frame=IDENTITY):
    bodies = [Body(.010, (0, 0, .01)), Body(.005, (lever[0], lever[1], .03))]
    caps = (force,)*3+(moment,)*3
    joint = Joint(0, 1, (0, 0, .02), frame, tuple(-x for x in caps), caps, kind=kind)
    return {'bodies': bodies, 'joints': [joint], 'contacts': ground()}


@pytest.mark.parametrize('kind,lever,status', [
    ('stud', (.02, 0), 'PASS'), ('fixed_oriented', (.02, 0), 'PASS'),
    ('hinge', (.02, 0), 'FAIL'), ('hinge', (0, .02), 'PASS'),
    ('hinge', (0, 0), 'PASS'), ('ball', (.02, 0), 'FAIL'),
    ('ball', (0, .02), 'FAIL'), ('ball', (0, 0), 'PASS'),
    ('axle_keyed', (.02, 0), 'PASS'), ('axle_free', (.02, 0), 'FAIL'),
    ('axle_free', (0, .02), 'PASS'), ('axle_free', (0, 0), 'PASS'),
    ('fixed_free_orientation', (.02, 0), 'FAIL'), ('fixed_free_orientation', (0, 0), 'PASS')])
def test_free_axes_cannot_supply_hidden_reaction(kind, lever, status):
    result = verify_articulated_equilibrium(**fixture(kind, lever))
    assert result['status'] == status, result
    if status == 'PASS':
        witness = np.asarray(result['witness']['joint_local_wrenches'])[0]
        np.testing.assert_allclose(witness[~reaction_mask(kind)], 0, atol=1e-10)


@pytest.mark.parametrize('kind', ['axle_keyed', 'axle_free'])
def test_free_axial_slide_cannot_hold_gravity(kind):
    R = ((1., 0, 0), (0, 0, 1.), (0, -1., 0))
    result = verify_articulated_equilibrium(**fixture(kind, (0, 0), frame=R))
    assert result['status'] == 'FAIL'


@pytest.mark.parametrize('kind', ['hinge', 'ball', 'axle_keyed', 'axle_free', 'fixed_oriented'])
def test_finite_capacity_is_not_removed_with_joint_release(kind):
    result = verify_articulated_equilibrium(**fixture(kind, (0, 0), force=.01))
    assert result['status'] == 'FAIL'
    assert result['connector_load']['minimum_capacity_multiplier'] == pytest.approx(.005*9.81/.01)


def test_articulated_model_does_not_change_historical_default_support():
    model, _ = cantilever()
    model['joints'] = [replace(model['joints'][0], kind='hinge')]
    assert verify_equilibrium(**model)['reason'] == 'unsupported_connector_mechanics'
    assert verify_articulated_equilibrium(**model)['status'] == 'FAIL'


def test_invalid_reaction_mask_is_unknown():
    model, _ = cantilever()
    assert verify_equilibrium(**model, reaction_masks=[[1]*6])['status'] == 'UNKNOWN'


def test_body_contacts_can_support_a_free_joint_without_welding():
    from e2brick_plus.physics import BodyContact
    model = fixture('ball', (.02, 0))
    # A vertical contact force at the child's COM balances its weight without
    # demanding a forbidden ball-joint moment.
    model['body_contacts'] = [BodyContact(1, 0, (.02, 0, .02), IDENTITY)]
    assert verify_articulated_equilibrium(**model)['status'] == 'PASS'

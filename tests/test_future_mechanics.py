from dataclasses import replace

import numpy as np
import pytest

from e2brick_plus.future_mechanics import AppliedLoad, equilibrium, sweep
from e2brick_plus.future_measurement import FIELDS, import_measurements
from e2brick_plus.physics import Body, Joint, GroundContact

IDENTITY = tuple(map(tuple, np.eye(3)))
HINGE = {'holding_nm': [-.08, .08], 'provenance': 'analytic fixture', 'uncertainty': 'SYNTHETIC'}
STUD = {'pullout_n': 1., 'bend_nm': .1, 'provenance': 'analytic fixture', 'uncertainty': 'SYNTHETIC'}


def model(kind, arm):
    return dict(
        bodies=[Body(2., (0., 0., .01)), Body(.01, (arm, 0., .02))],
        joints=[Joint(1, 0, (0., 0., .02), IDENTITY, (-20.,)*3 + (-1.,)*3,
                      (20.,)*3 + (1.,)*3, kind)],
        contacts=[GroundContact(0, (x, y, 0.)) for x in (-.4, .4) for y in (-.4, .4)],
    )


def test_free_hinge_holding_interval_and_infeasible_load():
    setup = model('hinge', .1)
    assert equilibrium(**setup)['status'] == 'FAIL'
    assert equilibrium(**setup, rigid=True)['status'] == 'PASS'
    result = equilibrium(**setup, capacities={0: HINGE})
    assert result['status'] == 'PASS'
    assert result['joint_local_wrenches'][0][4] == pytest.approx(-.00981)
    force = AppliedLoad(1, (.1, 0., .02), (0., 0., -1.), 1.)
    result = equilibrium(**setup, capacities={0: HINGE}, load=force)
    assert result['status'] == 'FAIL'
    assert result['joint_local_wrenches'][0][4] == pytest.approx(-.10981)


def test_sweep_doubles_moment_and_brackets_the_analytic_joint_limit():
    for arm in (.1, .2):
        setup = model('stud', arm)
        unit = AppliedLoad(1, (arm, 0., .02), (0., 0., -1.), 1.)
        result = equilibrium(**setup, capacities={0: STUD}, load=unit)
        assert result['joint_local_wrenches'][0][4] == pytest.approx(-(1 + .0981) * arm)
        # Local Y is the connector axis. Turn Z into Y in world space so
        # the relevant bending component is Tx/Tz for this fixture.
        rotation = ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.))
        setup['joints'][0] = replace(setup['joints'][0], frame=rotation)
        r = sweep(setup, unit, maximum_n=2., tolerance_n=.001, capacities={0: STUD})
        assert r['status'] == 'BRACKETED'
        lo, hi = r['bracket_n']
        assert lo <= .1 / arm - .0981 <= hi
        assert hi - lo <= .001
        assert r['failure_reason'] == 'connector_capacity_exceeded'


def test_combined_tension_bending_and_world_frame_rotation():
    setup = model('stud', 0.)
    load = AppliedLoad(1, (.1, 0., .02), (0., 1., 0.), .6)
    # Joint force opposes external +Y, so Fy=-0.6 N. Tz also reaches
    # -0.06 N m. Each component independently fits; the coupled law fails.
    assert equilibrium(**setup, load=load)['status'] == 'PASS'
    r = equilibrium(**setup, capacities={0: STUD}, load=load)
    assert r['status'] == 'FAIL'
    assert r['minimum_capacity_multiplier'] == pytest.approx(1.2)
    R = np.array(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)))
    point = lambda p: tuple(R @ p)
    rotated = {'bodies': [replace(b, com_m=point(b.com_m)) for b in setup['bodies']],
               'joints': [replace(j, point_m=point(j.point_m), frame=tuple(map(tuple, R @ j.frame)))
                          for j in setup['joints']],
               'contacts': [replace(c, point_m=point(c.point_m)) for c in setup['contacts']]}
    matching = equilibrium(**rotated, capacities={0: STUD},
                           load=replace(load, point_m=point(load.point_m), direction=point(load.direction)))
    assert matching['minimum_capacity_multiplier'] == pytest.approx(r['minimum_capacity_multiplier'])
    setup['bodies'][0] = replace(setup['bodies'][0], mass_kg=None)
    assert equilibrium(**setup, capacities={0: STUD})['status'] == 'UNKNOWN'


def test_measurement_role_is_disjoint(tmp_path):
    path = tmp_path / 'measure.csv'
    row = 'spec1,calibration,hinge,1,2,0,0,fixture,1,0,.10,1,.01,.002,0,slip,support1,pose1,log1'
    path.write_text(','.join(FIELDS) + '\n' + row + '\n')
    assert import_measurements(path)[0]['load_n'] == 1.
    with path.open('a') as stream:
        stream.write(row.replace('calibration', 'validation_specimen') + '\n')
    with pytest.raises(ValueError, match='crosses calibration'):
        import_measurements(path)


def test_hinge_measurement_matches_order_angle_and_flip():
    from types import SimpleNamespace
    from bricknet.graph import _EDGE_DT
    from e2brick_plus.future_mechanics import select_capacities

    edge = np.zeros(1, dtype=_EDGE_DT)
    edge[0]['a'], edge[0]['b'] = 0, 1
    edge[0]['family'], edge[0]['yaw'], edge[0]['flip'] = 'hinge', 30., True
    graph = SimpleNamespace(part_ids=[10, 20], edges=edge)
    data = dict(HINGE, family='hinge', ends=[[10, 0], [20, 0]], angle_deg=30., flip=True)
    assert select_capacities(graph, [data], 'unknown')[0] == {0: data}
    for unmeasured in (dict(data, ends=[[20, 0], [10, 0]]), dict(data, flip=False), dict(data, angle_deg=0.)):
        properties, coverage = select_capacities(graph, [unmeasured], 'unknown')
        assert not properties and coverage[0]['source'] == 'UNKNOWN'

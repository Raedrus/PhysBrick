"""Integration regressions for table assembly and independent release replay."""

import json
from dataclasses import replace
from pathlib import Path

import bricknet
import pytest

from e2brick_plus.opsd.config import InferenceConfig
from e2brick_plus.opsd.controller import OPSDLedger
from e2brick_plus.opsd.physics import load_opsd_profile, opsd_check, replay_opsd
from experiments.assembly_experience.procedure_model import steps
from experiments.physbrick_opsd.diagnostic.support_release import (
    TablePlan,
    certify_table_plan,
    explicit_road_wheels,
    floor_contact_parts,
)

ROOT = Path("outputs/thesis_physics/physbrick_opsd_20261209")
FIXTURE = ROOT / "wheel_support_diagnostic_20261211"


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def profile():
    return load_opsd_profile()


@pytest.fixture(scope="module")
def chassis():
    source = read(FIXTURE / "chassis_replay.json")
    program = "".join(row["action"] for row in source["frames"]["upright"]["sequence"])
    graph = bricknet.parse_ldr((FIXTURE / "chassis_upright.ldr").read_text())
    return TablePlan(program, "identity", "x180", tuple(range(7)), (3, 4, 5, 6)), graph, source


def test_wheel_last_chassis_inverted_then_upright(chassis, profile):
    plan, design, source = chassis
    released, record = certify_table_plan(plan, design, profile)
    assert released is not None
    assert record["status"] == "released"
    assert TablePlan.from_record(record) == plan
    assert record["turnover"] == "pending_robot_validation"
    assert [row["load"]["status"] for row in record["prefixes"]] == ["PASS"] * 7
    assert record["endpoint"]["status"] == record["endpoint"]["sat"]["status"] == record["endpoint"]["pybullet"]["status"] == "PASS"
    assert record["endpoint"]["floor_contact_design_parts"] == [3, 4, 5, 6]
    original = source["frames"]["upright"]["sequence"]
    for i, step in enumerate(steps(plan.program)):
        prefix = "".join(steps(plan.program)[:i]) + step
        state, _ = replay_opsd(prefix, plan.release_frame, mechanics=False)
        verdict = opsd_check(state.graph, profile)
        assert (verdict["status"], verdict["opsd_category"], verdict["opsd_reason"]) == tuple(
            original[i][key] for key in ("status", "category", "reason")
        )


def test_relative_shift_invalidates_chassis(chassis, profile):
    plan, design, _ = chassis
    shifted = design.transforms.copy()
    shifted[-1, 0, 3] += 1
    graph, record = certify_table_plan(plan, replace(design, transforms=shifted), profile)
    assert graph is None and record["status"] == "assembly_changed_design"


def test_budget_exhaustion_is_not_a_physics_verdict(chassis, profile):
    plan, design, _ = chassis
    ledger = OPSDLedger(float("inf"), InferenceConfig(placement_limit=2))
    graph, record = certify_table_plan(plan, design, profile, ledger=ledger)
    assert graph is None and record["status"] == "budget_exhausted"
    assert record["endpoint"] is None and ledger.placements == 2
    assert [row["load"]["status"] for row in record["prefixes"]] == ["PASS", "PASS"]


@pytest.mark.parametrize("path,expected", [
    ("model_scale_diagnostic_20261210/4b/runs/controller_fixes/C01_s0.json", "released"),
    ("model_scale_8b_diagnostic_20261210/race_car_32/0.6b/runs/controller_fixes/C02_s0.json", "release_rejected"),
    ("model_scale_8b_diagnostic_20261210/race_car_32/8b/runs/controller_fixes/C02_s0.json", "released"),
])
def test_single_frame_archive(path, expected, profile):
    archived = read(ROOT / path)
    candidate = archived["candidates"][0]
    plan = TablePlan.from_record(candidate)
    assert plan.assembly_frame == plan.release_frame == candidate["frame"]
    state, _ = replay_opsd(plan.program, plan.assembly_frame, profile=profile)
    graph, record = certify_table_plan(plan, state.graph, profile)
    assert record["status"] == expected
    assert record["endpoint"]["sat"]["status"] == candidate["verification"]["sat"]
    assert record["endpoint"]["pybullet"]["status"] == candidate["verification"]["pybullet"]
    assert record["endpoint"]["floor_contact_parts"] == floor_contact_parts(state.graph, profile)
    if archived["delivered"]:
        cad = bricknet.parse_ldr((ROOT / path).with_suffix(".ldr").read_text())
        assert graph is not None and record["endpoint"]["floor_contact_parts"] == floor_contact_parts(cad, profile)
    if candidate["parts"] == 32 and graph is not None:
        assert explicit_road_wheels(plan.program) == []


def test_missing_cog_remains_unverifiable(profile):
    plan = TablePlan("a plate, modified 2x2 with wheels holder | black\n", "identity", "identity", (0,))
    state, _ = replay_opsd(plan.program, mechanics=False)
    assert state is not None
    graph, record = certify_table_plan(plan, state.graph, profile)
    assert graph is None and record["status"] == "prefix_rejected"
    receipt = record["prefixes"][0]["load"]
    assert receipt["status"] == "UNKNOWN"
    assert receipt["opsd_category"] == "unverifiable"
    assert receipt["opsd_reason"] == "com_requires_review"

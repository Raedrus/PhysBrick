"""OPSD physics checker: holding torque for friction pins/click hinges and counterfactual freed-axis check."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import bricknet
import numpy as np
from bricknet.graph import _FIXED_ORIENTED, _part_info

from ..articulated_physics import (
    articulated_joint,
    check_articulated_realization,
    reaction_mask,
)
from ..future_mechanics import connection_loads, equilibrium
from ..physics import Joint
from ..physics_bricknet import LDRAW_TO_SI, LDU_M, prepare_assembly
from .geometry import AssemblyState, DEFAULT_RESOURCES, realize_reseated

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE_PATH = ROOT / "data/physical_properties/opsd_checker_profile_v1.json"

UNVERIFIABLE_REASONS = frozenset({
    "missing_mass_or_center_of_mass",
    "com_requires_review",
    "com_outside_dataset_scope",
    "com_requires_equal_density_assumption",
    "com_part_id_mismatch",
    "mass_registry_error",
    "no_verified_catalog_mass",
})

CLICK_HINGE_KEYWORDS = ("click", "locking", "ratchet", "finger")
CLICK_HINGE_SUBTYPES = frozenset({"2", "7"})


@lru_cache(maxsize=1)
def load_opsd_profile(profile_path: Path | str = DEFAULT_PROFILE_PATH, root: Path = ROOT) -> dict[str, Any]:
    """Load the OPSD checker profile and resolve registry paths against project root."""
    path = Path(profile_path)
    if not path.is_absolute():
        path = (root / path).resolve()
    profile = json.loads(path.read_text())
    for key in ("mass_registry", "com_registry"):
        val = Path(profile[key])
        if not val.is_absolute():
            val = (root / val).resolve()
        profile[key] = str(val)
    return profile


@lru_cache(maxsize=None)
def _part_has_friction_pin(part_id: int) -> bool:
    name = bricknet.load_catalog().id_to_name[part_id].lower()
    return "friction" in name and "without friction" not in name


@lru_cache(maxsize=None)
def _part_has_click_hinge(part_id: int) -> bool:
    name = bricknet.load_catalog().id_to_name[part_id].lower()
    return any(kw in name for kw in CLICK_HINGE_KEYWORDS)


def is_friction_pin_edge(graph, edge) -> bool:
    """True when an axle edge mates a pin+socket where the pin part specifies friction."""
    if str(edge["family"]) != "axle":
        return False
    a, b = int(edge["a"]), int(edge["b"])
    ac, bc = int(edge["a_conn"]), int(edge["b_conn"])
    pa, pb = int(graph.part_ids[a]), int(graph.part_ids[b])
    sa = _part_info(pa).conns[ac][1]
    sb = _part_info(pb).conns[bc][1]
    if {sa, sb} != {"pin", "socket"}:
        return False
    pin_pid = pa if sa == "pin" else pb
    return _part_has_friction_pin(pin_pid)


def is_click_hinge_edge(graph, edge) -> bool:
    """True when a hinge edge uses a click/locking/ratchet/finger hinge connector."""
    if str(edge["family"]) != "hinge":
        return False
    a, b = int(edge["a"]), int(edge["b"])
    ac, bc = int(edge["a_conn"]), int(edge["b_conn"])
    pa, pb = int(graph.part_ids[a]), int(graph.part_ids[b])
    sa = _part_info(pa).conns[ac][1]
    sb = _part_info(pb).conns[bc][1]
    if sa in CLICK_HINGE_SUBTYPES or sb in CLICK_HINGE_SUBTYPES:
        return True
    return _part_has_click_hinge(pa) or _part_has_click_hinge(pb)


def opsd_joint_builder(graph, edge, mats, shift, profile, index):
    """Build articulated joint, giving friction pins declared axial/holding torque bounds."""
    if not is_friction_pin_edge(graph, edge):
        return articulated_joint(graph, edge, mats, shift, profile, index)
    a, b = int(edge["a"]), int(edge["b"])
    ac, bc = int(edge["a_conn"]), int(edge["b_conn"])
    ia, ib = _part_info(graph.part_ids[a]), _part_info(graph.part_ids[b])
    fa, fb = mats[a] @ ia.frames[ac], mats[b] @ ib.frames[bc]
    point = (fa[:3, 3] + fb[:3, 3]) / 2
    force = float(profile["articulated_force_capacity_n"])
    moment = float(profile["articulated_moment_capacity_nm"])
    pin_axial = float(profile.get("friction_pin_axial_n", force))
    pin_torque = float(profile.get("friction_pin_holding_nm", moment))
    s = float(profile["strength_scale"])
    upper = np.array([force, pin_axial, force, moment, pin_torque, moment], dtype=float) * s
    lower = -upper
    frame = LDRAW_TO_SI @ fa[:3, :3]
    return Joint(
        a,
        b,
        tuple(LDRAW_TO_SI @ point * LDU_M + shift),
        tuple(map(tuple, frame)),
        tuple(lower),
        tuple(upper),
        kind="fixed_oriented",
        name=str(index),
    )


def _click_hinge_capacities(graph, profile) -> dict[int, dict[str, Any]]:
    capacities: dict[int, dict[str, Any]] = {}
    h = float(profile.get("click_hinge_holding_nm", profile.get("articulated_moment_capacity_nm", 0.001))) * float(
        profile["strength_scale"]
    )
    if h <= 0:
        return capacities
    for j, edge in enumerate(graph.edges):
        if is_click_hinge_edge(graph, edge):
            capacities[j] = {
                "provenance": "DECLARED_UNCALIBRATED_CLICK_HINGE_HOLDING_TORQUE",
                "uncertainty": "SYNTHETIC",
                "holding_nm": (-h, h),
            }
    return capacities


def _freed_joint_indices(joints: list[Joint], capacities: dict[int, dict[str, Any]]) -> list[int]:
    freed = []
    for j, joint in enumerate(joints):
        mask = reaction_mask(joint.kind).copy()
        if j in capacities and joint.kind == "hinge":
            mask[4] = True
        if not mask.all():
            freed.append(j)
    return freed


def _lock_freed_joints(joints: list[Joint], profile: dict[str, Any]) -> list[Joint]:
    force = float(profile["articulated_force_capacity_n"]) * float(profile["strength_scale"])
    moment = float(profile["articulated_moment_capacity_nm"]) * float(profile["strength_scale"])
    locked: list[Joint] = []
    for joint in joints:
        mask = reaction_mask(joint.kind)
        if mask.all():
            locked.append(joint)
            continue
        lo = list(joint.lower)
        hi = list(joint.upper)
        for ax in range(3):
            if not mask[ax]:
                lo[ax], hi[ax] = -force, force
        for ax in range(3, 6):
            if not mask[ax]:
                lo[ax], hi[ax] = -moment, moment
        locked.append(replace(joint, kind="fixed_oriented", lower=tuple(lo), upper=tuple(hi)))
    return locked


def _classify_unprepared(prepared: dict[str, Any]) -> str:
    reason = prepared.get("reason", "")
    if reason in UNVERIFIABLE_REASONS:
        return "unverifiable"
    if prepared.get("status") == "FAIL":
        return "fail"
    return "uncertain"


def opsd_check(
    graph,
    profile: dict[str, Any] | None = None,
    *,
    resources: Path = DEFAULT_RESOURCES,
    check_freed_axis_counterfactual: bool = True,
) -> dict[str, Any]:
    """Evaluate equilibrium and connector loads under OPSD environment fixes.

    Adds:
    - re-seating (seat_lowest_vertex)
    - catalog_masses_v3 + cog_v3 with distinct `unverifiable` category
    - declared holding torque for friction pins & click hinges
    - counterfactual locked-axis check classifying freed-axis-only failures as `uncertain`
    """
    os.environ.setdefault("BRICKNET_DATA", str(Path(resources).resolve()))
    profile = load_opsd_profile() if profile is None else profile
    from ..decisions import graph_payload

    identity_payload = {"graph": graph_payload(graph), "profile": profile, "opsd": True}
    receipt: dict[str, Any] = {
        "input_sha256": hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest(),
        "mechanics_profile": profile["mechanics_profile"],
        "solver_status": "NOT_RUN",
    }

    model, prepared = prepare_assembly(
        graph,
        Path(resources),
        profile,
        joint_builder=opsd_joint_builder,
        realization_checker=check_articulated_realization,
    )
    receipt.update(prepared)
    if model is None:
        receipt["opsd_category"] = _classify_unprepared(prepared)
        receipt["opsd_reason"] = prepared.get("reason", "unprepared")
        return receipt

    capacities = _click_hinge_capacities(graph, profile)
    friction_pins = [j for j, edge in enumerate(graph.edges) if is_friction_pin_edge(graph, edge)]
    click_hinges = sorted(capacities)
    receipt["holding_torque_joints"] = {"friction_pins": friction_pins, "click_hinges": click_hinges}
    receipt["joint_laws"] = [j.kind for j in model["joints"]]

    result = equilibrium(
        **model,
        capacities=capacities,
        gravity=profile["gravity_m_s2"],
        time_limit_s=profile["per_solve_time_limit_s"],
    )
    if profile.get("report_connection_loads"):
        receipt["connection_loads"] = connection_loads(graph, model["joints"], result)

    status = result["status"]
    reason = result["reason"]
    receipt.update(
        status=status,
        reason=reason,
        physics=result,
        solver_status=result.get("solver_status", result.get("equilibrium", {}).get("solver_status", "NOT_RUN")),
    )

    if status == "PASS":
        receipt["opsd_category"] = "pass"
        receipt["opsd_reason"] = reason
        return receipt

    if status == "UNKNOWN":
        receipt["opsd_category"] = "unverifiable" if reason in UNVERIFIABLE_REASONS else "uncertain"
        receipt["opsd_reason"] = reason
        return receipt

    # status == "FAIL"
    freed = _freed_joint_indices(model["joints"], capacities)
    if check_freed_axis_counterfactual and freed:
        locked_joints = _lock_freed_joints(model["joints"], profile)
        locked_result = equilibrium(
            model["bodies"],
            locked_joints,
            model["contacts"],
            model["body_contacts"],
            capacities={},
            gravity=profile["gravity_m_s2"],
            time_limit_s=profile["per_solve_time_limit_s"],
        )
        receipt["freed_axis_counterfactual"] = {
            "tested": True,
            "freed_joints": freed,
            "locked_status": locked_result["status"],
            "locked_reason": locked_result["reason"],
        }
        if locked_result["status"] == "PASS":
            receipt["opsd_category"] = "uncertain"
            receipt["opsd_reason"] = "freed_axis_only_failure"
            return receipt

    receipt["opsd_category"] = "fail"
    receipt["opsd_reason"] = reason
    return receipt


def replay_opsd(
    program: str,
    frame: str = "identity",
    *,
    profile: dict[str, Any] | None = None,
    resources: Path = DEFAULT_RESOURCES,
    mechanics: bool = True,
) -> tuple[AssemblyState | None, list[dict[str, Any]]]:
    """Step-by-step independent OPSD replay certification."""
    from experiments.assembly_experience.procedure_model import steps

    profile = load_opsd_profile() if (mechanics and profile is None) else profile
    state = AssemblyState()
    receipts: list[dict[str, Any]] = []
    for action in steps(program):
        nxt, reason = realize_reseated(state, action, frame, resources)
        event: dict[str, Any] = {"action": action, "geometry": reason, "accepted": False}
        if nxt is None:
            receipts.append(event)
            return None, receipts
        if mechanics:
            verdict = opsd_check(nxt.graph, profile=profile, resources=resources)
            event["load"] = {
                k: verdict[k]
                for k in (
                    "status",
                    "reason",
                    "opsd_category",
                    "opsd_reason",
                    "input_sha256",
                    "connection_loads",
                    "solver_status",
                    "holding_torque_joints",
                    "freed_axis_counterfactual",
                )
                if k in verdict
            }
            physics = verdict.get("physics", {})
            if "minimum_capacity_multiplier" in physics:
                event["load"]["minimum_capacity_multiplier"] = physics["minimum_capacity_multiplier"]
            if verdict["status"] != "PASS":
                receipts.append(event)
                return None, receipts
        event["accepted"] = True
        receipts.append(event)
        state = nxt
    return state, receipts

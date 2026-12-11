"""Check a fixed assembly order on a supported face and check its separate release pose."""

import re
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import bricknet
import numpy as np

from e2brick_plus.opsd.config import FRAMES, InferenceConfig
from e2brick_plus.decisions import graph_payload, subgraph
from e2brick_plus.forest_geometry import floor_distances
from e2brick_plus.opsd.controller import OPSDLedger, _gate_candidate
from e2brick_plus.opsd.geometry import AssemblyState, DEFAULT_RESOURCES, reseat_transforms
from e2brick_plus.opsd.judges import pybullet_stability_judge, sat_collision_judge
from e2brick_plus.opsd.physics import opsd_check, replay_opsd
from e2brick_plus.opsd.prompts import frame_rotation
from e2brick_plus.physics_bricknet import LDU_M
from experiments.assembly_experience.procedure_model import steps


@dataclass(frozen=True)
class TablePlan:
    program: str
    assembly_frame: str
    release_frame: str
    installation_to_design: tuple[int, ...]
    required_support_parts: tuple[int, ...] = ()

    @classmethod
    def from_record(cls, record):
        version = record.get("version")
        if version is None:
            program = record["program"]
            return cls(program, record["frame"], record["frame"], tuple(range(len(steps(program)))))
        if version != 1:
            raise ValueError(f"Unsupported table plan version {version}")
        return cls(record["program"], record["assembly_frame"], record["release_frame"],
                   tuple(record["installation_to_design"]), tuple(record["required_support_parts"]))


def profile_fingerprint(profile):
    registries = {key: sha256(Path(profile[key]).read_bytes()).hexdigest() for key in ("mass_registry", "com_registry")}
    return sha256(json.dumps({"profile": profile, "registry_hashes": registries}, sort_keys=True).encode()).hexdigest()


def explicit_road_wheels(program):
    """Return explicit road rims and molded wheel units, counting a rim and a tyre once."""
    parsed = bricknet.parse_sample(program)
    names = bricknet.load_catalog().id_to_name
    return [i for i, part in enumerate(parsed.tree.parts)
            if re.match(r"^wheel (?:rim\b|\d+(?:[. x]|$))", names[part.part_id])
            and "holder" not in names[part.part_id]]


def released_graph(state, frame):
    delta = frame_rotation(frame) @ state.rotation.T
    mats = state.graph.transforms.copy()
    mats[:, :3, :] = delta @ mats[:, :3, :]
    mats, _ = reseat_transforms(state.graph.part_ids, mats)
    return replace(state.graph, transforms=mats)


def floor_contact_parts(graph, profile):
    tolerance = profile["contact_tolerance_m"] / LDU_M
    return np.flatnonzero(np.abs(floor_distances(graph, DEFAULT_RESOURCES)) <= tolerance).tolist()


def contacted_support_parts(graph, required, contacts):
    """Let an attached tyre carry floor contact for its rim."""
    names = bricknet.load_catalog().id_to_name
    touched = set(contacts)
    for edge in graph.edges:
        if edge["family"] != "fixed":
            continue
        a, b = int(edge["a"]), int(edge["b"])
        for rim, tyre in ((a, b), (b, a)):
            if rim in required and tyre in contacts and names[graph.part_ids[tyre]].startswith(("tyre ", "tire ")):
                touched.add(rim)
    return required & touched


def matches_design(graph, design, order):
    if set(order) != set(range(len(design.part_ids))) or len(order) != len(design.part_ids):
        return False
    indexed = subgraph(design, order)
    def edges(assembly):
        return {(str(e['family']), frozenset(((int(e['a']), int(e['a_conn'])),
                                             (int(e['b']), int(e['b_conn']))))) for e in assembly.edges}
    if graph.part_ids != indexed.part_ids or graph.colors != indexed.colors or edges(graph) != edges(indexed):
        return False
    actual = np.linalg.inv(graph.transforms[0]) @ graph.transforms
    expected = np.linalg.inv(indexed.transforms[0]) @ indexed.transforms
    return bool(np.allclose(actual[:, :3, :3], expected[:, :3, :3], atol=1e-5, rtol=0)
                and np.allclose(actual[:, :3, 3], expected[:, :3, 3], atol=1e-3, rtol=0))


def record_endpoint(graph, profile, fingerprint, cache=None):
    key = sha256(json.dumps({"graph": graph_payload(graph), "profile": fingerprint,
                             "support": "table_y0"}, sort_keys=True).encode()).hexdigest()
    if cache is not None and key in cache:
        return cache[key]
    verdict = opsd_check(graph, profile)
    sat = sat_collision_judge(graph)
    pybullet = pybullet_stability_judge(graph, profile)
    endpoint = {"status": verdict["status"], "category": verdict["opsd_category"],
                "reason": verdict["opsd_reason"], "input_sha256": verdict["input_sha256"],
                "sat": sat, "pybullet": pybullet, "floor_contact_parts": floor_contact_parts(graph, profile)}
    if cache is not None:
        cache[key] = endpoint
    return endpoint


def certify_table_plan(plan, design, profile, *, fingerprint=None, ledger=None, cache=None):
    """Independently verify table-supported prefixes and a freestanding release of the same design."""
    fingerprint = fingerprint or profile_fingerprint(profile)
    record = {
        "version": 1, "program": plan.program, "assembly_frame": plan.assembly_frame,
        "release_frame": plan.release_frame, "installation_to_design": list(plan.installation_to_design),
        "required_support_parts": list(plan.required_support_parts), "profile_sha256": fingerprint,
        "floor_contact_tolerance_ldu": profile["contact_tolerance_m"] / LDU_M,
        "support": "table_y0", "prefixes": [], "endpoint": None,
    }
    state = AssemblyState()
    actions = steps(plan.program)
    if not actions or len(actions) != len(plan.installation_to_design):
        record["status"] = "invalid_installation_order"
        return None, record
    if ledger is None:
        cap = len(actions) + 1
        ledger = OPSDLedger(float("inf"), InferenceConfig(placement_limit=cap, geometry_limit=cap, check_limit=cap))
    elif not ledger.cfg.mechanics:
        raise ValueError("Table certification requires a strict mechanics ledger")
    for action in actions:
        if not ledger.available():
            record["status"] = "budget_exhausted"
            return None, record
        nxt, verdict = _gate_candidate(state, action, plan.assembly_frame, ledger, profile,
                                       DEFAULT_RESOURCES, Counter())
        prefix = {**verdict, "support": "table_y0"}
        record["prefixes"].append(prefix)
        if nxt is None:
            record["status"] = "prefix_rejected"
            return None, record
        prefix["floor_contact_parts"] = floor_contact_parts(nxt.graph, profile)
        prefix["floor_contact_design_parts"] = [plan.installation_to_design[i] for i in prefix["floor_contact_parts"]]
        if state.depth:
            rise = float(state.graph.transforms[0, 1, 3] - nxt.graph.transforms[0, 1, 3])
            if rise > 1e-6:
                prefix["handling_required"] = {"kind": "reseat_lifts_installed_parts", "lift_ldu": rise}
        state = nxt

    if not matches_design(state.graph, design, plan.installation_to_design):
        record["status"] = "assembly_changed_design"
        return None, record
    if not ledger.available():
        record["status"] = "budget_exhausted"
        return None, record
    ledger.geometry_calls += 1
    ledger.checks += 1
    released = released_graph(state, plan.release_frame)
    if not matches_design(released, design, plan.installation_to_design):
        record["status"] = "release_changed_design"
        return None, record
    assembly_transform = state.graph.transforms[0]
    release_transform = released.transforms[0]
    record.update(assembly_transform=assembly_transform.tolist(), release_transform=release_transform.tolist(),
                  assembly_to_release=(release_transform @ np.linalg.inv(assembly_transform)).tolist(),
                  turnover="pending_robot_validation" if plan.release_frame != plan.assembly_frame else "none")
    check_start = monotonic()
    endpoint = record_endpoint(released, profile, fingerprint, cache)
    ledger.check_seconds += monotonic() - check_start
    design_requirements = set(plan.required_support_parts)
    required = {i for i, design_id in enumerate(plan.installation_to_design) if design_id in design_requirements}
    supporting = contacted_support_parts(released, required, endpoint["floor_contact_parts"])
    has_contacts = required == supporting and len(required) == len(design_requirements)
    record["endpoint"] = {**endpoint, "required_contacts_present": has_contacts,
                          "supporting_required_parts": sorted(plan.installation_to_design[i] for i in supporting),
                          "floor_contact_design_parts": [plan.installation_to_design[i]
                                                         for i in endpoint["floor_contact_parts"]]}
    pass_physics = endpoint["status"] == endpoint["sat"]["status"] == endpoint["pybullet"]["status"] == "PASS"
    record["status"] = "released" if pass_physics and has_contacts else "release_rejected"
    return (released if record["status"] == "released" else None), record


def plan_support_and_release(program, profile, *, preferred_frame, required_support_parts, release_frames=FRAMES):
    """Find a strict fixed-face execution of this order, then evaluate it without temporary support."""
    required = set(required_support_parts)
    faces = (preferred_frame, *(frame for frame in FRAMES if frame != preferred_frame))
    assembly_attempts = []
    for frame in faces:
        state, replay = replay_opsd(program, frame, profile=profile, mechanics=True)
        assembly_attempts.append({"frame": frame, "passed_prefixes": sum(event["accepted"] for event in replay),
                                  "sequence": replay})
        if state is not None and state.depth:
            break
    else:
        return None, {"status": "no_supported_order", "assembly_attempts": assembly_attempts, "release_attempts": []}

    record = {"assembly_frame": state.frame, "parts": state.depth, "assembly_attempts": assembly_attempts,
              "release_attempts": [], "required_support_parts": sorted(required)}
    for frame in release_frames:
        graph = released_graph(state, frame)
        contacts = floor_contact_parts(graph, profile)
        supporting = contacted_support_parts(graph, required, contacts)
        attempt = {"frame": frame, "floor_contact_parts": contacts, "supporting_required_parts": sorted(supporting)}
        record["release_attempts"].append(attempt)
        if required != supporting:
            attempt["status"] = "required_floor_contacts_missing"
            continue
        verdict = opsd_check(graph, profile)
        attempt.update(mechanics=verdict["status"], reason=verdict["opsd_reason"],
                       checker_input_sha256=verdict["input_sha256"])
        if verdict["status"] != "PASS":
            continue
        sat = sat_collision_judge(graph)
        pybullet = pybullet_stability_judge(graph, profile)
        attempt.update(sat=sat["status"], pybullet=pybullet["status"])
        if sat["status"] == pybullet["status"] == "PASS":
            record.update(status="released", release_frame=frame, reorientation=frame != state.frame)
            return graph, record
    record["status"] = "no_certified_release"
    return None, record

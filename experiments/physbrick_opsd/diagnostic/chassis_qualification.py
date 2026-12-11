"""Qualify the saved chassis digitally, leaving tool hardware and forces unmeasured."""

import json
from dataclasses import replace
from time import monotonic

import bricknet
import numpy as np
from bricknet.graph import _part_info
from scipy.spatial.transform import Rotation

from e2brick_plus.decisions import subgraph
from e2brick_plus.future_mechanics import AppliedLoad, equilibrium
from e2brick_plus.opsd.config import InferenceConfig
from e2brick_plus.opsd.controller import OPSDLedger
from e2brick_plus.opsd.geometry import DEFAULT_RESOURCES
from e2brick_plus.opsd.judges import sat_collision_judge
from e2brick_plus.opsd.physics import load_opsd_profile, opsd_joint_builder, replay_opsd
from e2brick_plus.physics_bricknet import LDRAW_TO_SI, LDU_M, collider_geometry, prepare_assembly

from run_diagnostic import ROOT, save
from search import costs, design_order
from support_release import TablePlan, certify_table_plan
from vehicle_features import CAT, wheel_mounts


def vertices(graph):
    return [collider_geometry(str(DEFAULT_RESOURCES / "cvx" / f"{CAT.id_to_stem[part]}.cvx.obj"))[0]
            @ mat[:3, :3].T + mat[:3, 3] for part, mat in zip(graph.part_ids, graph.transforms)]


def box_corners(lo, hi):
    return np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T


def qualify_wheel_insertion(graph, profile):
    rows = []
    for host, mounts in wheel_mounts(graph).items():
        for wheel, port in mounts.items():
            prior = subgraph(graph, range(wheel))
            attached = subgraph(graph, range(wheel + 1))
            host_port = graph.transforms[host] @ _part_info(graph.part_ids[host]).frames[port]
            axis = host_port[:3, 1]
            outward = axis * np.sign(axis @ (graph.transforms[wheel, :3, 3] - graph.transforms[host, :3, 3]))
            assert abs(np.linalg.norm(outward) - 1) < 1e-5
            # Two thin rectangular fingers across the horizontal rim diameter. Use an
            # AABB screen for the fingers plus SAT for the moving LEGO part itself.
            collision_samples = []
            min_tool_floor = float("inf")
            overlaps = set()
            held = vertices(attached)[wheel]
            wlo, whi = held.min(0), held.max(0)
            _, cy, cz = (wlo + whi) / 2
            fingers = [box_corners((x0, cy - 2.5, cz - 2.5), (x1, cy + 2.5, cz + 2.5))
                       for x0, x1 in ((wlo[0] - 4, wlo[0]), (whi[0], whi[0] + 4))]
            environment = [(pts.min(0), pts.max(0)) for pts in vertices(prior)]
            for distance in range(24, -1, -2):
                travel = outward * distance
                mats = attached.transforms.copy()
                mats[-1, :3, 3] += travel
                probe = sat_collision_judge(replace(attached, transforms=mats))
                if probe["status"] != "PASS":
                    collision_samples.append({"offset_ldu": distance, "sat": probe})
                for pad in fingers:
                    moved = pad + travel
                    low, high = moved.min(0), moved.max(0)
                    min_tool_floor = min(min_tool_floor, -float(high[1]))
                    overlaps.update(i for i, (lo, hi) in enumerate(environment)
                                    if np.all(high > lo) and np.all(low < hi))
            model, prepared = prepare_assembly(prior, DEFAULT_RESOURCES, profile, joint_builder=opsd_joint_builder)
            force_samples = []
            if model is not None:
                for value in (0.0, 0.01, 0.05, 0.10):
                    load = AppliedLoad(host, tuple(LDRAW_TO_SI @ host_port[:3, 3] * LDU_M),
                                       tuple(LDRAW_TO_SI @ -outward), value)
                    check = equilibrium(**model, load=load, gravity=profile["gravity_m_s2"],
                                        time_limit_s=profile["per_solve_time_limit_s"])
                    force_samples.append({"force_n": value, "status": check["status"], "reason": check["reason"]})
            rows.append({"wheel": wheel, "carrier": host, "host_port": port, "port_world_ldu": host_port[:3, 3].tolist(),
                         "insertion_direction_ldraw": (-outward).tolist(), "nominal_finger_boxes_ldu": [p.tolist() for p in fingers],
                         "tool_floor_min_ldu": min_tool_floor, "finger_aabb_conflicts": sorted(overlaps),
                         "wheel_sat_conflicts": collision_samples, "loading_samples": force_samples,
                         "load_preparation": prepared["status"]})
    return sorted(rows, key=lambda row: row["wheel"])


def qualify_turnover(graph, profile):
    # Pads press on the two long plate faces between the axle stations.
    pads = [box_corners((-35, -6, z0), (-25, -2, z1)) for z0, z1 in ((-24, -20), (20, 24))]
    geometry = vertices(graph)
    conflicts = []
    for pad in pads:
        plo, phi = pad.min(0), pad.max(0)
        conflicts.append([i for i, pts in enumerate(geometry)
                          if np.all(phi > pts.min(0) + 1e-6) and np.all(plo < pts.max(0) - 1e-6)])
    centre = np.array([-30., -4., 0.])
    cloud = np.vstack([*geometry, *pads])
    minima = []
    for degrees in range(0, 181, 5):
        rotation = Rotation.from_euler("x", degrees, degrees=True)
        lifted = rotation.apply(cloud - centre) + centre + np.array([0., -120., 0.])
        minima.append(-float(lifted[:, 1].max()))
    model, _ = prepare_assembly(graph, DEFAULT_RESOURCES, profile, joint_builder=opsd_joint_builder)
    masses = np.array([body.mass_kg for body in model["bodies"]])
    cg = np.average(np.array([body.com_m for body in model["bodies"]]), axis=0, weights=masses)
    weight = float(masses.sum() * profile["gravity_m_s2"])
    lever = float(np.linalg.norm(cg - LDRAW_TO_SI @ centre * LDU_M))
    return {"grasp": "parallel jaws on opposing long plate faces between axles", "pad_aabb_conflicts": conflicts,
            "pad_vertices_ldu": [p.tolist() for p in pads], "grip_center_ldu": centre.tolist(),
            "lift_ldu": 120, "turn_angle_deg": 180, "rotation_sample_deg": 5,
            "sampled_underside_clearance_ldu": min(minima), "model_weight_n": weight,
            "model_gravity_moment_upper_bound_nm": weight * lever,
            "normal_force_per_jaw": "at least weight / (2 * measured pad friction) in the horizontal-jaw pose, before safety margin",
            "physical_grip_capacity": "unmeasured", "physical_trajectory": "untested"}


def run(out):
    source = ROOT / "wheel_support_diagnostic_20261211/chassis_replay.json"
    archive = json.loads(source.read_text())
    code = "".join(row["action"] for row in archive["frames"]["upright"]["sequence"])
    profile = load_opsd_profile()
    target, _ = replay_opsd(code, "x180", mechanics=False)
    attempts, certificate = [], {}
    ledger = OPSDLedger(monotonic() + 30, InferenceConfig(placement_limit=96, geometry_limit=96, check_limit=96))

    def complete(candidate, order):
        # This regression fixes the expected installation order and upright release pose.
        if tuple(order) != tuple(range(7)):
            return False
        verified, receipt = certify_table_plan(TablePlan(candidate.text, candidate.frame, "x180", tuple(order),
                                                          (3, 4, 5, 6)), target.graph, profile, ledger=ledger)
        certificate.update(receipt)
        return verified is not None

    placed = design_order(target, ledger, profile, attempts, complete=complete, deferred_parts=(3, 4, 5, 6))
    assert placed is not None and certificate["status"] == "released"
    assert certificate["assembly_frame"] == "identity" and certificate["release_frame"] == "x180"
    save(out / "chassis_certificate.json", {"source": str(source), "order_attempts": attempts, "cost": costs(ledger),
                                          "plan": certificate})
    save(out / "chassis_handling.json", {"scope": "digital geometry and declared-force sensitivity",
                                        "supported_during_installation": "table_y0",
                                        "freestanding_release": certificate["endpoint"],
                                        "wheel_insertion": qualify_wheel_insertion(placed.graph, profile),
                                        "turnover": qualify_turnover(placed.graph, profile),
                                        "hardware_execution": "pending", "rolling_test": "pending"})

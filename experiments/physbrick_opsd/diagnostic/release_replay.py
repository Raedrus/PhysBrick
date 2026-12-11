"""Measure stock geometry and certify fixed vehicle designs without changing their placements."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import monotonic

import bricknet
import numpy as np
from bricknet.graph import _build_tree, _graph_from_arrays
from bricknet.score import collision_free_prefix
from scipy.spatial.transform import Rotation

from experiments.physbrick_opsd.diagnostic.vehicle_geometry import hub_axis, roadwheel
from e2brick_plus.dataset import graph_fingerprint
from e2brick_plus.forest_geometry import floor_distances
from e2brick_plus.opsd.config import FRAMES, InferenceConfig
from e2brick_plus.opsd.controller import OPSDLedger
from e2brick_plus.opsd.geometry import AssemblyState, DEFAULT_RESOURCES, realize_reseated, reseat_transforms
from e2brick_plus.opsd.physics import load_opsd_profile
from e2brick_plus.opsd.prompts import frame_rotation
from experiments.assembly_experience.procedure_model import steps
from experiments.physbrick_opsd.diagnostic.release_native import write_json
from experiments.physbrick_opsd.diagnostic.search import connected_bfs, costs
from experiments.physbrick_opsd.diagnostic.support_release import (
    TablePlan, certify_table_plan, contacted_support_parts, floor_contact_parts, profile_fingerprint,
)


def reference_graphs(manifest):
    path = next(path for path in manifest["source_artifact_sha256"] if path.endswith("derived_graphs.npz"))
    with np.load(path, allow_pickle=False) as archive:
        pids, colors, kind, idx, yaw, flip, rot = [archive[k] for k in (
            "part_ids", "colors", "edge_kind", "edge_idx", "edge_yaw", "edge_flip", "edge_rot")]
        poses = archive["transforms"] if "transforms" in archive.files else None
        nodes, edges = archive["node_ptr"], archive["edge_ptr"]
        for case in manifest["cases"]:
            ref = case["reference"]
            if ref is None:
                continue
            i = ref["graph_index"]
            n, e = slice(*nodes[i:i+2]), slice(*edges[i:i+2])
            graph = _graph_from_arrays(pids[n], colors[n], kind[e], idx[e], yaw[e], flip[e], rot[e],
                                       None if poses is None else poses[n])
            assert graph_fingerprint(graph) == ref["graph_sha256"]
            yield case, replace(graph, transforms=np.asarray(bricknet.decode_graph(graph))) if poses is None else graph


def wheel_mounting(graph):
    """Locate two distinct opposed axle stations, allowing the hubs their own carriers."""
    wheels = tuple(i for i, pid in enumerate(graph.part_ids) if roadwheel(pid))
    if len(wheels) != 4:
        return wheels, None, "wrong_road_wheel_count"
    poses = graph.transforms
    axes = np.asarray([poses[i, :3, :3] @ hub_axis(graph.part_ids[i]) for i in wheels])
    lateral = axes[0]
    if np.min(np.abs(axes @ lateral)) < .95:
        return wheels, None, "hub_axes_disagree"
    names = bricknet.load_catalog().id_to_name
    body = {i for i, pid in enumerate(graph.part_ids)
            if i not in wheels and not names[pid].startswith(("tyre ", "tire "))}
    mounted = set()
    for edge in graph.edges:
        a, b = int(edge["a"]), int(edge["b"])
        if edge["family"] in ("axle", "fixed", "hinge"):
            if a in wheels and b in body:
                mounted.add(a)
            if b in wheels and a in body:
                mounted.add(b)
    if mounted != set(wheels):
        return wheels, None, "unmounted_wheel"
    positions = poses[list(wheels), :3, 3]
    mx = positions.mean(axis=0)
    def across(a, b):
        shift = positions[a] - positions[b]
        axial = float(shift @ lateral)
        return (abs(axial) >= 12 and np.linalg.norm(shift - axial * lateral) <= 4
                and ((positions[a] - mx) @ lateral) * ((positions[b] - mx) @ lateral) < 0)
    for b in range(1, 4):
        c, d = [i for i in range(1, 4) if i != b]
        if across(0, b) and across(c, d):
            front = .5 * (positions[0] + positions[b] - positions[c] - positions[d])
            distance = np.linalg.norm(front - (front @ lateral) * lateral)
            if distance >= 12:
                return wheels, (lateral, front, mx, body), None
    return wheels, None, "opposed_wheel_stations_unresolved"


def intended_vehicle_pose(graph):
    wheels, layout, reason = wheel_mounting(graph)
    if layout is None:
        return wheels, None, reason
    lateral, longitudinal, hub_center, body = layout
    down = np.cross(lateral, longitudinal)
    down /= np.linalg.norm(down)
    height = float((graph.transforms[sorted(body), :3, 3].mean(axis=0) - hub_center) @ down)
    if abs(height) < 2:
        return wheels, None, "body_above_axles_unresolved"
    if height > 0:
        down = -down
    return wheels, down, None


def orient_graph(graph, down):
    matrices = graph.transforms.copy()
    if down is not None:
        target = np.array([0., 1., 0.])
        cross = np.cross(down, target)
        norm = np.linalg.norm(cross)
        if norm > 1e-8:
            rot = Rotation.from_rotvec(cross / norm * np.arctan2(norm, down @ target)).as_matrix()
        else:
            rot = np.eye(3) if down @ target > 0 else frame_rotation("x180")
        matrices[:, :3, :] = rot @ matrices[:, :3, :]
    return replace(graph, transforms=matrices)


def wheel_last(order, parents, wheels):
    if not order:
        return order
    pending = list(order[1:])
    result, installed = [order[0]], {order[0]}
    while pending:
        next_id = next((i for i in pending if i not in wheels and parents[i][0] in installed), None)
        if next_id is None:
            next_id = next(i for i in pending if parents[i][0] in installed)
        pending.remove(next_id)
        result.append(next_id)
        installed.add(next_id)
    return tuple(result)


def bounded_replay(graph, native, budget, profile=None):
    profile = load_opsd_profile() if profile is None else profile
    fingerprint = profile_fingerprint(profile)
    started = monotonic()
    ledger = OPSDLedger(started + budget["wall_seconds"], InferenceConfig(
        placement_limit=budget["placement_limit"], geometry_limit=budget["geometry_limit"], check_limit=budget["check_limit"]))
    wheels, down, intent_issue = intended_vehicle_pose(graph)
    upright = orient_graph(graph, down)
    try:
        seated, _ = reseat_transforms(upright.part_ids, upright.transforms)
        upright = replace(upright, transforms=seated)
        heights = floor_distances(upright, DEFAULT_RESOURCES)
        roots = sorted(range(len(graph.part_ids)), key=lambda i: (abs(heights[i]), i))
        ideal_contacts = contacted_support_parts(upright, set(wheels), floor_contact_parts(upright, profile))
    except (OSError, ValueError):
        roots = list(range(len(graph.part_ids)))
        ideal_contacts = set()
    orders = []
    native_order = tuple(range(len(graph.part_ids)))
    if native:
        orders.append((native_order, native, "native"))
        roots = [0, *(i for i in roots if i != 0)]
    deferred_orders = []
    for root in roots[:budget["max_root_candidates"]]:
        order, parents = connected_bfs(graph, root)
        if len(order) != len(graph.part_ids):
            continue
        orders.append((order, None, "breadth_first"))
        deferred_orders.append((wheel_last(order, parents, wheels), None, "wheel_last"))
    # Give the first eligible wheel-last ordering a chance before exhausting all breadth-first roots.
    if deferred_orders:
        orders.insert(min(2, len(orders)), deferred_orders[0])
        orders.extend(deferred_orders[1:])

    attempts = []
    used = set()
    released = None
    max_prefix = 0
    stop = "orders_exhausted"
    cache = {}
    for order, program, method in orders:
        if order in used:
            continue
        used.add(order)
        if program is None:
            _, parents = connected_bfs(graph, order[0])
            try:
                program = bricknet.serialize_tree(_build_tree(graph, order, parents)).rstrip("\n") + "\n"
            except (KeyError, ValueError) as exc:
                attempts.append({"method": method, "prefixes_passed": 0,
                                 "first_reject": {"geometry": "native_serialization", "reason": str(exc)},
                                 "root": order[0], "order": list(order)})
                continue
        release = None
        if down is not None:
            local_down = graph.transforms[order[0], :3, :3].T @ down
            release = next((f for f in FRAMES if np.allclose(frame_rotation(f) @ local_down, [0, 1, 0], atol=.08)), None)
        for frame in FRAMES:
            if not ledger.available() or len(attempts) >= budget["max_order_frame_hypotheses"]:
                stop = "budget_exhausted"
                break
            plan = TablePlan(program, frame, release or frame, order, wheels)
            result, record = certify_table_plan(plan, graph, profile, fingerprint=fingerprint, ledger=ledger, cache=cache)
            passed = sum(prefix["accepted"] for prefix in record["prefixes"])
            max_prefix = max(max_prefix, passed)
            first_reject = next((p for p in record["prefixes"] if not p["accepted"]), None)
            attempts.append({"method": method, "intended_frame_representable": release is not None,
                             "prefixes_passed": passed, "first_reject": first_reject, "certificate": record})
            if release is not None and result is not None:
                released, stop = result, "released"
                break
            if passed == len(order) and down is None:
                stop = "intended_release_unresolved"
                break
        if stop != "orders_exhausted":
            break
    return released, upright, {"status": stop, "max_passed_prefix": max_prefix, "intended_pose_issue": intent_issue,
                               "required_wheels": list(wheels), "intended_contact_wheels": sorted(ideal_contacts),
                               "attempts": attempts, "replay_seconds": monotonic() - started, **costs(ledger)}


def raw_and_geometry(text, budget):
    start = monotonic()
    code = text.rstrip("\n") + "\n" if text else ""
    parsed = bricknet.parse_sample(code)
    raw = None
    stock_count = 0
    if len(parsed.tree.parts):
        raw = bricknet.tree_to_graph(parsed.tree)
        raw = replace(raw, transforms=np.asarray(bricknet.decode_graph(raw)))
        stock_count = collision_free_prefix(parsed.tree)
    state = AssemblyState()
    first_reject = None
    for action in steps(code)[:budget["max_prefixes"]]:
        if monotonic() - start >= budget["wall_seconds"]:
            first_reject = {"geometry": "geometry_time_cap", "action": action, "step": state.depth + 1}
            break
        candidate, reason = realize_reseated(state, action, "identity")
        if candidate is None:
            first_reject = {"geometry": reason, "action": action, "step": state.depth + 1}
            break
        if stock_count is None or candidate.depth > stock_count:
            first_reject = {"geometry": "stock_collider_unavailable" if stock_count is None else "stock_collision",
                            "action": action, "step": state.depth + 1}
            break
        state = candidate
    row = {"proposed_parts": len(steps(code)), "parsed_parts": len(parsed.tree.parts), "parse_error": str(parsed.error) if parsed.error else None,
           "stock_collision_free_parts": stock_count, "geometry_parts": state.depth, "first_geometry_reject": first_reject,
           "geometry_seconds": monotonic() - start}
    return raw, state, row


def save_cad(directory, stem, graph):
    if graph is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.ldr"
    path.write_text(bricknet.graph_to_ldr(graph))
    return str(path)


def replay_task(task):
    folder, case, seed, budget, reference, profile_path = task
    name = case["id"] if seed is None else f"{case['id']}_s{seed}"
    dest = folder / "replays" / f"{name}.json"
    if dest.exists():
        return name, "already_written"
    cads = folder / "cad" / name
    if seed is None:
        profile = load_opsd_profile(profile_path) if profile_path is not None else None
        released, upright, strict = bounded_replay(reference, "", budget["strict_replay"], profile)
        row = {"case_id": case["id"], "source_id": case["source_id"], "reference": True, "strict": strict,
               "cads": {"reference": save_cad(cads, "reference", upright), "strict": save_cad(cads, "strict", released)}}
    else:
        native = json.loads((folder / "native" / f"{name}.json").read_text())
        raw, state, row = raw_and_geometry(native["text"], budget["geometry"])
        strict = {"status": "empty_geometry"}
        released = upright = None
        if state.graph is not None:
            released, upright, strict = bounded_replay(state.graph, state.text, budget["strict_replay"])
        if raw is not None:
            _, raw_down, _ = intended_vehicle_pose(raw)
            raw = orient_graph(raw, raw_down)
        row.update(case_id=case["id"], seed=seed, reference=False, strict=strict,
                   certified_parts=len(released.part_ids) if released is not None else 0,
                   **{k: native[k] for k in ("native_tokens", "raw_end_token_id", "stop_reason", "model_seconds")},
                   cads={"native": save_cad(cads, "native", raw), "geometry": save_cad(cads, "geometry", upright),
                         "strict": save_cad(cads, "strict", released)})
    write_json(dest, row)
    return name, row["strict"]["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--reference-profile", type=Path, help="Run a versioned reference replay sensitivity")
    args = parser.parse_args()
    manifest = json.loads(args.protocol.read_text())
    folder, budget = args.protocol.parent, manifest["budgets"]
    if args.reference_profile is not None:
        folder = folder / "reference_size_profile"
    tasks = [(folder, case, None, budget, graph, args.reference_profile) for case, graph in reference_graphs(manifest)]
    if not args.references_only and args.reference_profile is None:
        tasks += [(folder, case, seed, budget, None, None) for case in manifest["cases"] for seed in case["seeds"]
                  if (folder / "native" / f"{case['id']}_s{seed}.json").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(replay_task, tasks):
            print(*result, flush=True)


if __name__ == "__main__":
    main()

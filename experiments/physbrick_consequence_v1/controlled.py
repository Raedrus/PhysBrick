"""Public task, finite native menus, exact nominal branch grading."""

from collections import Counter
from functools import lru_cache
import hashlib
from itertools import islice
import json
from time import monotonic

import bricknet
from bricknet.graph import _part_info
from bricknet.tree import i2id, id2i
import numpy as np

from attachments import key
from controller import Ledger, check_step, replay
from decoding import connector_directions, interleave
from execute_plan import local_pose
from joint_coverage import JointMenus
from port_binding import receiving_port
from procedure_model import part, steps
from e2brick_plus.physics_bricknet import collider_geometry
from world import RES

CAT = bricknet.load_catalog()
IDENTITY = np.eye(3).tolist()
GRAVITY = np.array([0., 1., 0.])
LIMIT = {"A": 6, "B": 4, "C": 4}
RAW_LIMIT = 48
GOALS = ("A", "B", "C")
FEATURES = (
    ("host_height", "axis_gravity", "floor_clearance", "b_compatible", "c_compatible",
     "b_axis_gravity", "c_axis_gravity", "b_extent_minus_clearance", "c_extent_minus_clearance"),
    tuple(f"{goal}_{field}" for goal in ("b", "c")
          for field in ("center", "plus_u", "minus_u", "plus_v", "minus_v",
                        "hit_center", "hit_plus_u", "hit_minus_u", "hit_plus_v", "hit_minus_v", "port_floor")),
    ("load_multiplier", "load_multiplier_missing", "max_force_n", "max_moment_nm", "load_rows", "load_rows_missing"),
)


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def public_case(family, program, frame=IDENTITY):
    parsed = bricknet.parse_sample(program)
    if parsed.error:
        return None, None, "parse"
    tree = parsed.tree
    commands = steps(program)
    if len(commands) < 5:
        return None, None, "too_short"
    for depth in range(2, len(commands) - 2):
        parents = [tree.edges[index - 1].parent for index in range(depth, depth + 3)]
        if parents[0] >= depth or parents[1] != depth or parents[2] not in (depth, depth + 1):
            continue
        witness = commands[depth:depth + 3]
        parts = [dict(zip(("mould", "colour"), part(command), strict=True)) for command in witness]
        goals = {"A": parts[0]}
        for i, role in enumerate(("B", "C"), 1):
            goals[role] = parts[i] | {"parent": GOALS[parents[i] - depth], "joint": witness[i].splitlines()[1].split()[1]}
        prefix = "".join(commands[:depth])
        public = dict(family_id=family, case_id=digest([family, depth, frame]), prefix=prefix, depth=depth,
                      frame=frame, frame_hash=digest(frame), prefix_hash=digest(prefix), goal_hash=digest(goals), goals=goals)
        return public, dict(case_id=public["case_id"], actions=witness, source_program=program), None
    return None, None, "no_connected_abc_window"


def geometry_status(reason):
    if reason == "PASS":
        return "PASS"
    if (reason.startswith(("collision", "colliding")) or reason in {
        "ground_plane_penetration", "installed_pose_changed", "connector_reconstruction",
        "interpenetration", "unconnected", "disconnected", "inconsistent_joint_frames", "aabb_overlap",
    }):
        return "FAIL"
    return "UNKNOWN"


def verify_goal(state, candidate, host, joint, goal):
    child = state.depth - 1
    pid, color = CAT.name_to_id[goal["mould"]], CAT.color_to_code[goal["colour"]]
    assert (state.graph.part_ids[child], state.graph.colors[child]) == (pid, color)
    pair = sorted(((host, candidate["host_port"]), (child, candidate["child_port"])))
    assert any(sorted(((int(edge["a"]), int(edge["a_conn"])), (int(edge["b"]), int(edge["b_conn"])))) == pair
               and str(edge["family"]) == joint for edge in state.graph.edges)


def grade_witness(public, actions):
    end, receipts = replay(public["prefix"] + "".join(actions), np.asarray(public["frame"]), mechanics=True)
    assert end is not None and end.depth == public["depth"] + 3, (public["case_id"], receipts[-1])
    parsed = bricknet.parse_sample(end.text).tree
    for i, role in enumerate(GOALS):
        goal = public["goals"][role]
        edge = parsed.edges[public["depth"] + i - 1]
        graph_edge = bricknet.tree_to_graph(parsed).edges[public["depth"] + i - 1]
        if i:
            assert edge.parent == public["depth"] + GOALS.index(goal["parent"])
            assert str(graph_edge["family"]) == goal["joint"]
        else:
            assert edge.parent < public["depth"]
        assert part(actions[i]) == (goal["mould"], goal["colour"])
    return dict(program=end.text, actions=actions, replay=receipts, program_hash=digest(end.text),
                load_solves=sum("load" in row for row in receipts), goal_verified=True)


def occupied_ports(graph):
    return {(int(edge[side]), int(edge[side + "_conn"])) for edge in graph.edges for side in ("a", "b")}


def child_port(command, child):
    fields = command.split()
    return (_part_info(child).flat_of[fields[3], None, id2i(fields[4])]
            if fields[0] in {"stud", "axle"} else
            _part_info(child).flat_of[str(id2i(fields[1])),
                "on" if fields[2] == "in" else "in", id2i(fields[4])])


class Catalogue:
    def __init__(self, table, profiles):
        self.table = table
        self.profiles = JointMenus(profiles)

    @lru_cache(maxsize=8192)
    def by_port(self, host, child, joint):
        commands = self.profiles.get(host, child)
        empirical = self.table.get(key(host, child), ())
        groups = {}
        for command in dict.fromkeys(interleave([commands, empirical])):
            if joint and command.split()[0] != joint:
                continue
            try:
                port = receiving_port(command, host)
            except (ValueError, IndexError, KeyError):
                continue
            groups.setdefault(port, []).append(command)
        return groups

    def raw(self, state, child, hosts, joint):
        occupied = occupied_ports(state.graph)
        def port_commands(host, port, commands):
            return ((host, port, command) for command in commands)

        def host_ports(host):
            groups = self.by_port(state.graph.part_ids[host], child, joint)
            return interleave(port_commands(host, port, commands)
                              for port, commands in groups.items() if (host, port) not in occupied)

        return interleave(host_ports(host) for host in hosts)

    def menu(self, state, public, role, *, cap=None):
        goal = public["goals"][role]
        hosts = list(range(public["depth"])) if role == "A" else [public["depth"] + GOALS.index(goal["parent"])]
        child = CAT.name_to_id[goal["mould"]]
        declaration = f"{i2id(state.depth)} {goal['mould']} | {goal['colour']}\n"
        distinct, raw = [], []
        signatures, commands = set(), set()
        limit = LIMIT[role] if cap is None else cap
        stream = self.raw(state, child, hosts, goal.get("joint"))
        for host, port, command in islice(stream, RAW_LIMIT):
            action = declaration + f"{i2id(host)} {command}\n"
            try:
                hpid = state.graph.part_ids[host]
                rel = local_pose(hpid, child, command)
                cport = child_port(command, child)
            except (IndexError, ValueError, KeyError):
                rel = None
            if rel is None:
                raw.append(dict(action=action, disposition="invalid_joint_command"))
                continue
            pose = state.graph.transforms[host] @ rel
            signature = (host, port, cport, tuple(np.rint(pose[:3].ravel() * 1e5).astype(int)))
            if action in commands or signature in signatures:
                raw.append(dict(action=action, disposition="duplicate_pose_or_command"))
                continue
            signatures.add(signature)
            commands.add(action)
            if len(distinct) == limit:
                raw.append(dict(action=action, disposition="distinct_cap"))
                break
            row = dict(action_id=digest([public["case_id"], state.text, action]), action=action, host=host,
                       host_port=port, child_port=cport, joint=command.split()[0], pose=pose.tolist(),
                       rank=len(distinct))
            distinct.append(row)
            raw.append(dict(action=action, disposition="admitted"))
        truncated = bool(len(raw) == RAW_LIMIT or (raw and raw[-1]["disposition"] == "distinct_cap"))
        return distinct, dict(role=role, state_hash=digest(state.text), raw=raw, distinct=len(distinct), truncated=truncated)


@lru_cache(maxsize=4096)
def vertices(pid):
    path = RES / "cvx" / (CAT.id_to_stem[pid] + ".cvx.obj")
    return collider_geometry(str(path))[0]


def world_vertices(pid, pose):
    return vertices(pid) @ pose[:3, :3].T + pose[:3, 3]


def free_ports(graph, catalogue, host, host_pid, target, joint, *, blocked=()):
    occupied = occupied_ports(graph) | set(blocked)
    return [port for port in catalogue.by_port(host_pid, target, joint) if (host, port) not in occupied]


def ray_clearance(origin, axis, boxes, extent):
    clear = extent
    for lower, upper in boxes:
        stationary = np.abs(axis) < 1.e-8
        if np.any(stationary & ((origin < lower) | (origin > upper))):
            continue
        x = np.flatnonzero(~stationary)
        t1, t2 = (lower[x] - origin[x]) / axis[x], (upper[x] - origin[x]) / axis[x]
        entry, exit_at = max(0., float(np.minimum(t1, t2).max())), float(np.maximum(t1, t2).min())
        if entry <= exit_at:
            clear = min(clear, entry)
    return float(clear)


def gravity_features(point, axis, hull, gravity=GRAVITY, floor=0.):
    return (float(floor - point @ gravity), float(axis @ gravity), float(floor - (hull @ gravity).max()))


def candidate_features(prefix, public, candidate, catalogue, load=None, *, local=True):
    graph = prefix.graph
    pose = np.asarray(candidate["pose"])
    host = candidate["host"]
    hp = candidate["host_port"]
    a = CAT.name_to_id[public["goals"]["A"]["mould"]]
    host_pid = graph.part_ids[host]
    frame = graph.transforms[host] @ _part_info(host_pid).frames[hp]
    axis = graph.transforms[host][:3, :3] @ connector_directions(host_pid)[hp]
    base = gravity_features(frame[:3, 3], axis, world_vertices(a, pose))
    box_cloud = [(cloud.min(0), cloud.max(0)) for cloud in
                 (world_vertices(pid, mat) for pid, mat in zip(graph.part_ids, graph.transforms, strict=True))]
    counts, axes, interactions, probe_features = [], [], [], []
    approach = 0.
    poses = {"A": (a, pose, candidate["child_port"])}
    for role in ("B", "C"):
        goal = public["goals"][role]
        target = CAT.name_to_id[goal["mould"]]
        points = vertices(target)
        extent = float(np.linalg.norm(np.ptp(points, axis=0)))
        if goal["parent"] not in poses:
            counts.append(0)
            axes.append(0.)
            interactions.append(extent)
            probe_features.extend([0.] * 11)
            continue
        parent_pid, parent_pose, used = poses[goal["parent"]]
        choices = catalogue.by_port(parent_pid, target, goal["joint"])
        measurements = []
        for port, commands in choices.items():
            if port == used:
                continue
            matrix = parent_pose @ _part_info(parent_pid).frames[port]
            direction = parent_pose[:3, :3] @ connector_directions(parent_pid)[port]
            if np.linalg.norm(direction) < 1.e-8:
                direction = matrix[:3, 1]
            origin = matrix[:3, 3]
            u, v = matrix[:3, 0], matrix[:3, 2]
            next_pose = parent_pose @ local_pose(parent_pid, target, commands[0])
            transformed = world_vertices(target, next_pose)
            offsets = (np.ptp(transformed @ u) / 4, np.ptp(transformed @ v) / 4)
            boxes = box_cloud
            if goal["parent"] == "B":
                a_cloud = world_vertices(a, pose)
                boxes = [*boxes, (a_cloud.min(0), a_cloud.max(0))]
            shifts = [np.zeros(3), offsets[0] * u, -offsets[0] * u, offsets[1] * v, -offsets[1] * v] if local else [np.zeros(3)]
            distances = [ray_clearance(origin + shift, direction, boxes, extent) for shift in shifts]
            measurements.append((distances, float(direction @ GRAVITY), -float(origin @ GRAVITY), port,
                                 next_pose, child_port(commands[0], target)))
        counts.append(len(measurements))
        if not measurements:
            axes.append(0.)
            interactions.append(extent)
            probe_features.extend([0.] * 11)
            continue
        distances, axis_g, port_floor, _, next_pose, next_used = max(measurements, key=lambda r: (r[0][0], -r[3]))
        if role == "B":
            poses["B"] = (target, next_pose, next_used)
        axes.append(axis_g)
        interactions.append(extent - distances[0])
        approach += distances[0]
        probe_features.extend([*distances, *[int(d < extent) for d in distances], port_floor])
    load = load or {}
    multiplier = load.get("minimum_capacity_multiplier")
    defined = multiplier is not None and np.isfinite(multiplier)
    edges = load.get("connection_loads") or []
    force = [float(np.linalg.norm(row["force_local_n"])) for row in edges if row.get("force_local_n") is not None]
    moment = [float(np.linalg.norm(row["moment_local_nm"])) for row in edges if row.get("moment_local_nm") is not None]
    physics = [float(multiplier) if defined else 0., int(not defined), max(force, default=0.), max(moment, default=0.),
               len(edges), int(not (force and moment))]
    return dict(geometry=[*base, *counts, *axes, *interactions], clearance=probe_features,
                load=physics, geometry_order=[-sum(counts), -approach, candidate["rank"]])


def reduce_branch(positive, unresolved):
    return "SUCCESS" if positive else "UNRESOLVED" if unresolved else "NO_SUCCESS_IN_MENU"


def label_case(public, catalogue, *, attempts_limit=126):
    began = monotonic()
    rotation = np.asarray(public["frame"])
    start, prefix_replay = replay(public["prefix"], rotation, mechanics=True)
    assert start is not None and start.depth == public["depth"]
    ledger = Ledger(float("inf"), placement_limit=attempts_limit, check_limit=attempts_limit, geometry_limit=attempts_limit)
    menus, receipts, labels, proofs = [], [], [], []
    join = {k: public[k] for k in ("family_id", "case_id", "frame_hash", "prefix_hash", "goal_hash")}
    initial_images = set()

    def expand(state, role, parent_id):
        options, proposed = catalogue.menu(state, public, role)
        menus.append(join | proposed | {"parent_id": parent_id, "candidates": options})
        return options

    def test(state, option, role, parent_id):
        if not ledger.available():
            event = {"geometry": "not_tested", "accepted": False, "reason": "interrupted_search"}
            outcome, status = None, "UNKNOWN"
        else:
            outcome, event = check_step(state, option["action"], rotation, ledger, mechanics=True)
            status = event.get("load", {}).get("status") or geometry_status(event["geometry"])
            if outcome:
                verify_goal(outcome, option, option["host"], option["joint"], public["goals"][role])
        receipts.append(join | dict(event=event, action_id=option["action_id"], parent_id=parent_id, role=role,
                                    command=option["action"], frame=public["frame"], verdict=status,
                                    goal_verified=bool(outcome), result_hash=digest(outcome.text) if outcome else None))
        return outcome, status, event

    for a in expand(start, "A", None):
        aid = a["action_id"]
        sa, sa_status, event = test(start, a, "A", None)
        if not sa:
            labels.append(join | dict(action_id=aid, immediate=sa_status, label=None, witness_hash=None))
            continue
        features = candidate_features(start, public, a, catalogue, event.get("load"))
        successful, uncertain = [], False
        bs = expand(sa, "B", aid)
        for b in bs:
            bid = b["action_id"]
            sb, status, _ = test(sa, b, "B", aid)
            uncertain |= status == "UNKNOWN"
            if not sb:
                continue
            for c in expand(sb, "C", bid):
                sc, status, _ = test(sb, c, "C", bid)
                uncertain |= status == "UNKNOWN"
                if sc:
                    successful.append((b, c, sc.text))
        witness = None
        if successful:
            b, c, code = successful[0]
            witness = digest(code)
            if witness not in initial_images:
                initial_images.add(witness)
                proofs.append(grade_witness(public, [a["action"], b["action"], c["action"]]) | {"witness_hash": witness})
        labels.append(join | dict(action_id=aid, immediate="PASS", label=reduce_branch(successful, uncertain),
                                  witness_hash=witness, features=features))
    assert sum(r["event"]["geometry"] != "not_tested" for r in receipts) == ledger.placements <= attempts_limit
    assert sum("load" in r["event"] for r in receipts) == ledger.checks
    return dict(public=public, menus=menus, receipts=receipts, labels=labels, proofs=proofs,
                prefix_replay=prefix_replay, cost=dict(placements=ledger.placements, geometry=ledger.geometry_calls,
                checks=ledger.checks, prefix_replay=len(prefix_replay), validation_replays=sum(len(r["replay"]) for r in proofs),
                raw=sum(len(m["raw"]) for m in menus), duplicates=sum(r["disposition"]=="duplicate_pose_or_command"
                for m in menus for r in m["raw"]), elapsed_s=monotonic() - began))

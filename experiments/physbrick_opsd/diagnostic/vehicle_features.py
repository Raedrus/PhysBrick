"""Small vehicle pilot using the existing axle layout measures and catalogue ports."""

from collections import defaultdict
from itertools import islice

import bricknet
import numpy as np
from bricknet.tree import i2id

from experiments.physbrick_opsd.diagnostic.vehicle_geometry import (
    assembly, box, hub_axis, local_pose, opposite, roadwheel, stations,
)

from e2brick_plus.opsd.config import FRAMES
from support_release import contacted_support_parts, floor_contact_parts, released_graph

CAT = bricknet.load_catalog()
PLATE = "plate 2x6"
CARRIER = "brick 2x4 with pins"
RIM = "wheel rim 14x18 with 8 spokes"
KIT = (PLATE, CARRIER, RIM)
PART_IDS = {name: i for i, name in enumerate(CAT.id_to_name)}


def is_tyre(name):
    return name.startswith(("tyre ", "tire "))


def wheel_ids(graph):
    return [i for i, part in enumerate(graph.part_ids) if roadwheel(part)] if graph is not None else []


def axle_layout(graph, count):
    wheels, pairs = assembly(graph)
    return (len(wheels) == len(wheel_ids(graph)) == count and stations(graph) == count // 2
            and all(opposite(graph, a, b) for a, b in pairs))


def release_choice(state, profile, count, ledger):
    """Find an upright candidate using mounted horizontal hubs and wheel-floor contact."""
    wheels = wheel_ids(state.graph)
    trials, candidates = [], []
    if len(wheels) != count:
        return None, {"layout_match": False, "wheel_count": len(wheels), "status": "wheel_count_mismatch"}
    for frame in FRAMES:
        if not ledger.available():
            return None, {"layout_match": any(t["layout_match"] for t in trials), "wheel_count": len(wheels),
                          "status": "budget_exhausted", "trials": trials}
        ledger.geometry_calls += 1
        graph = released_graph(state, frame)
        contacts = floor_contact_parts(graph, profile)
        matched = axle_layout(graph, count)
        grounded = contacted_support_parts(graph, set(wheels), contacts) == set(wheels)
        mounts = {i for i, part in enumerate(graph.part_ids) if CAT.id_to_name[part] == CARRIER}
        body = sorted(set(range(state.depth)) - set(wheels) - mounts
                      - {i for i, part in enumerate(graph.part_ids) if is_tyre(CAT.id_to_name[part])})
        # LDraw Y points down. Body above the hub plane breaks a contact-symmetric tie.
        body_height = float(graph.transforms[wheels, 1, 3].mean() - graph.transforms[body, 1, 3].mean()) if body else None
        trials.append({"frame": frame, "layout_match": matched, "floor_contacts": contacts,
                       "all_wheels_grounded": grounded, "body_above_hubs_ldu": body_height})
        if matched and grounded:
            candidates.append((frame, body_height))
    layout = any(t["layout_match"] for t in trials)
    if len(candidates) > 1:
        upright = [(frame, height) for frame, height in candidates if height is not None and height > 2]
        if len(upright) == 1:
            candidates = upright
    status = "candidate_pose" if len(candidates) == 1 else "ambiguous_use_pose" if candidates else "use_pose_unresolved"
    return (candidates[0][0] if len(candidates) == 1 else None), {
        "status": status, "layout_match": layout, "wheel_count": len(wheels), "trials": trials,
    }


def wheel_mounts(graph):
    mounts = defaultdict(dict)
    wheels = set(wheel_ids(graph))
    for edge in graph.edges:
        if edge["family"] not in ("axle", "fixed", "hinge"):
            continue
        a, b = int(edge["a"]), int(edge["b"])
        for rim, host, port in ((a, b, int(edge["b_conn"])), (b, a, int(edge["a_conn"]))):
            if rim in wheels and host not in wheels and not is_tyre(CAT.id_to_name[graph.part_ids[host]]):
                mounts[host][rim] = port
    return mounts


def carrier_actions(state, rescue, carriers, excluded):
    graph = state.graph
    root = graph.transforms[0]
    forward = root[:3, 0]
    root_id, carrier_id = graph.part_ids[0], PART_IDS[CARRIER]
    low, high = box(root_id, root)
    centre = (low + high) / 2
    if abs(forward[1]) > 0.15:
        return
    anchor = graph.transforms[carriers[0]] if carriers else None
    span = np.linalg.norm((high - low) * forward)
    offset = (anchor[:3, 3] - centre) @ forward if anchor is not None else span / 4
    target = centre - np.sign(offset) * span / 4 * forward
    lateral = np.cross(forward, [0, 1, 0])
    declaration = f"{i2id(state.depth)} {CARRIER} | light bluish grey\n"
    ranked = {}
    for command in rescue.candidates(root_id, carrier_id):
        action = f"{declaration}a {command}\n"
        if action in excluded or not command.startswith("stud "):
            continue
        relative = local_pose(root_id, carrier_id, command)
        if relative is None:
            continue
        pose = root @ relative
        axis = pose[:3, :3] @ hub_axis(carrier_id)
        if abs(axis @ lateral) < 0.98 or pose[1, 3] > root[1, 3] - 8:
            continue
        if anchor is not None:
            delta = pose[:3, 3] - anchor[:3, 3]
            if not (abs(delta @ axis) < 5 and abs(delta[1]) <= 3 and abs(delta @ forward) >= 44):
                continue
        key = tuple(np.round(pose[:3].ravel(), 5))
        horizontal_error = np.linalg.norm((pose[:3, 3] - target)[[0, 2]])
        ranked.setdefault(key, (float(horizontal_error), action))
    yield from (action for _, action in sorted(ranked.values())[:16])


def rim_actions(state, rescue, declaration, rim_id, excluded):
    graph = state.graph
    mounts = wheel_mounts(graph)
    ranked = {}
    for host, host_id in enumerate(graph.part_ids):
        if CAT.id_to_name[host_id] != CARRIER or len(mounts[host]) >= 2:
            continue
        carrier = graph.transforms[host]
        axis = carrier[:3, :3] @ hub_axis(host_id)
        if abs(axis[1]) > 0.15:
            continue
        low, high = box(host_id, carrier)
        outer_edge = (high - low) @ np.abs(axis) / 2
        sibling = graph.transforms[next(iter(mounts[host]))] if mounts[host] else None
        for command in rescue.candidates(host_id, rim_id):
            action = f"{declaration}{i2id(host)} {command}\n"
            if action in excluded or command.split()[0] not in ("axle", "fixed", "hinge"):
                continue
            relative = local_pose(host_id, rim_id, command)
            if relative is None:
                continue
            pose = carrier @ relative
            if abs((pose[:3, :3] @ hub_axis(rim_id)) @ axis) < 0.98:
                continue
            offset = (pose[:3, 3] - carrier[:3, 3]) @ axis
            if abs(offset) < outer_edge - 2:
                continue
            if sibling is None:
                score = (1, abs(offset), abs(float(pose[1, 3] - carrier[1, 3])))
            else:
                delta = pose[:3, 3] - sibling[:3, 3]
                lateral = delta @ axis
                if (sibling[:3, 3] - carrier[:3, 3]) @ axis * offset >= 0 or abs(lateral) < 12:
                    continue
                error = np.linalg.norm(delta - lateral * axis)
                if error >= 2:
                    continue
                score = (0, round(float(error), 4), abs(offset + (sibling[:3, 3] - carrier[:3, 3]) @ axis))
            key = (host, *np.round(pose[:3].ravel(), 5))
            ranked.setdefault(key, (score, action))
    yield from (action for _, action in sorted(ranked.values())[:24])


class WheelIntent:
    """Retain wheel requirements across prefix rejection and rebind to actual installed parts."""

    def __init__(self, wheel_count, body_color):
        self.wheel_count = wheel_count
        self.body_color = body_color
        self.pending = {}
        self.intended_frame = None
        self.complete_chassis = None

    def defer(self, action):
        declaration = action.splitlines()[0].partition(" ")[2] if action else ""
        name = declaration.partition(" |")[0]
        if name in PART_IDS and (roadwheel(PART_IDS[name]) or is_tyre(name)):
            self.pending[declaration] = None

    def snapshot(self, state):
        return {"requested": self.wheel_count, "installed": len(wheel_ids(state.graph)),
                "pending_declarations": list(self.pending), "intended_release_frame": self.active_frame(state)}

    def active_frame(self, state):
        if self.complete_chassis is not None and state.text.startswith(self.complete_chassis.text):
            return self.intended_frame
        return None

    def commit(self, state, profile, ledger):
        if self.active_frame(state) is None and len(wheel_ids(state.graph)) == self.wheel_count:
            frame, _ = release_choice(state, profile, self.wheel_count, ledger)
            if frame:
                self.intended_frame = frame
                self.complete_chassis = state

    def preserves_contacts(self, previous, candidate, profile, ledger):
        frame = self.active_frame(previous)
        if frame is None:
            return True
        wheels = set(wheel_ids(candidate.graph))
        if len(wheels) != self.wheel_count or not ledger.available():
            return False
        ledger.geometry_calls += 1
        graph = released_graph(candidate, frame)
        return contacted_support_parts(graph, wheels, floor_contact_parts(graph, profile)) == wheels

    def actions(self, state, rescue, excluded):
        graph = state.graph
        installed = len(wheel_ids(graph))
        carriers = [i for i, part in enumerate(graph.part_ids) if CAT.id_to_name[part] == CARRIER] if graph is not None else []
        if not state.depth:
            yield f"a {PLATE} | {self.body_color}\n"
            return
        if len(carriers) < self.wheel_count // 2 and installed < self.wheel_count:
            yield from carrier_actions(state, rescue, carriers, excluded)
        names = list(islice(self.pending, 3))
        if installed < self.wheel_count:
            names.append(f"{RIM} | black")
        for proposal in dict.fromkeys(names):
            name = proposal.partition(" |")[0]
            if installed >= self.wheel_count and not is_tyre(name):
                continue
            declaration = f"{i2id(state.depth)} {proposal}\n"
            if is_tyre(name):
                offers = (action for action in rescue.candidate_actions(state, declaration, exclude=excluded)
                          if action.splitlines()[1].split()[1] == "fixed")
                yield from islice(offers, 6)
            else:
                yield from rim_actions(state, rescue, declaration, PART_IDS[name], excluded)

    def progress(self, old, new):
        graph = new.graph
        part = graph.part_ids[-1]
        name = CAT.id_to_name[part]
        if not old.depth:
            return name == PLATE
        if name == CARRIER:
            other = [i for i, pid in enumerate(graph.part_ids[:-1]) if CAT.id_to_name[pid] == CARRIER]
            if not other:
                return True
            mat, previous = graph.transforms[-1], graph.transforms[other[0]]
            axis, other_axis = mat[:3, :3] @ hub_axis(part), previous[:3, :3] @ hub_axis(part)
            d = mat[:3, 3] - previous[:3, 3]
            return bool(abs(axis @ other_axis) > 0.98 and abs(d @ axis) < 5 and abs(d[1]) <= 3
                        and np.linalg.norm(d - axis * (d @ axis)) >= 16)
        if roadwheel(part):
            i = new.depth - 1
            for host, mounts in wheel_mounts(graph).items():
                if i not in mounts or len(set(mounts.values())) != len(mounts) or len(mounts) > 2:
                    continue
                if len(mounts) == 1 or opposite(graph, *mounts):
                    return True
            return False
        if is_tyre(name):
            i = new.depth - 1
            return any(edge["family"] == "fixed" and i in (int(edge["a"]), int(edge["b"]))
                       and any(w in (int(edge["a"]), int(edge["b"])) for w in wheel_ids(graph)) for edge in graph.edges)
        return False

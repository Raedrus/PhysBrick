"""Axle and wheel geometry used by the release diagnostics.

These helpers come from the assembly-planner, open-placement and axle-subassembly
experiments. They use the same catalogue and geometry without loading those
experiments' cohort and fixture archives.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import re

import bricknet
import numpy as np
from bricknet.graph import _part_info

from e2brick_plus.opsd.geometry import DEFAULT_RESOURCES
from e2brick_plus.physics_bricknet import collider_geometry


@lru_cache(maxsize=8192)
def corners(part_id):
    stem = bricknet.load_catalog().id_to_stem[part_id]
    points, _ = collider_geometry(str(DEFAULT_RESOURCES / "cvx" / f"{stem}.cvx.obj"))
    bounds = np.stack([points.min(0), points.max(0)], axis=1)
    return np.array(np.meshgrid(*bounds)).T.reshape(-1, 3)


def box(part_id, pose):
    points = corners(part_id) @ pose[:3, :3].T + pose[:3, 3]
    return points.min(0), points.max(0)


@lru_cache(maxsize=150000)
def local_pose(host_id, child_id, command):
    names = bricknet.load_catalog().id_to_name
    program = f"a {names[host_id]} | white\nb {names[child_id]} | white\na {command}\n"
    parsed = bricknet.parse_sample(program)
    if parsed.error:
        return None
    graph = bricknet.tree_to_graph(parsed.tree)
    return np.asarray(bricknet.decode_graph(graph)[1])


def roadwheel(part_id):
    name = bricknet.load_catalog().id_to_name[part_id]
    return bool(re.match(r"^wheel (?:rim\b|\d+(?:[. x]|$))", name)) and "holder" not in name


@lru_cache(maxsize=512)
def hub_axis(part_id):
    info = _part_info(part_id)
    for kind in ("hinge", "axle", "fixed"):
        choices = [info.frames[i, :3, 1] for i, connector in enumerate(info.conns) if connector[0] == kind]
        if choices:
            axes = np.stack(choices)
            _, vectors = np.linalg.eigh(axes.T @ axes)
            return vectors[:, -1]
    low, high = box(part_id, np.eye(4))
    return np.eye(3)[np.argmin(high - low)]


def line(p, m):
    return m[:3, :3] @ hub_axis(p)


def aligned(g, i, j, *, horizontal=True):
    a, b = g.transforms[[i, j]]
    ax = line(g.part_ids[i], a)
    bx = line(g.part_ids[j], b)
    delta = b[:3, 3] - a[:3, 3]
    width = abs(delta @ ax)
    return bool(
        abs(ax @ bx) > 0.98
        and width >= 12
        and np.linalg.norm(delta - (delta @ ax) * ax) < 2
        and (not horizontal or abs(ax[1]) < 0.15)
    )


def assembly(g, colour=None):
    if g is None:
        return [], []
    wheels = [
        i
        for i, p in enumerate(g.part_ids)
        if roadwheel(p)
        and (colour is None or g.colors[i] == colour)
        and abs((g.transforms[i, :3, :3] @ hub_axis(p))[1]) < 0.16
    ]
    # An axle needs a non-wheel common carrier and two mechanically mated, aligned hubs.
    contacts = defaultdict(set)
    for e in g.edges:
        a, b = int(e["a"]), int(e["b"])
        if str(e["family"]) not in ("hinge", "axle", "fixed"):
            continue
        if a in wheels and b not in wheels:
            contacts[a].add(b)
        if b in wheels and a not in wheels:
            contacts[b].add(a)
    axes = []
    for u, v in combinations(wheels, 2):
        if contacts[u] & contacts[v] and aligned(g, u, v):
            axes.append((u, v))
    return wheels, axes


def stations(g, colour=None):
    wheels, axes = assembly(g, colour)
    if not axes:
        return 0
    for a, b in combinations(axes, 2):
        if set(a) & set(b):
            continue
        a0, a1 = g.transforms[list(a), :3, 3]
        b0, b1 = g.transforms[list(b), :3, 3]
        u = (a1 - a0) / np.linalg.norm(a1 - a0)
        v = (b1 - b0) / np.linalg.norm(b1 - b0)
        d = (b1 + b0 - a1 - a0) / 2
        if (
            abs(u @ v) > 0.98
            and abs(d[1]) <= 3
            and abs(d @ u) < 5
            and np.linalg.norm(d - u * (d @ u)) >= 16
        ):
            return 2
    return 1


def opposite(g, i, j):
    contact = defaultdict(dict)
    for e in g.edges:
        a, b = int(e["a"]), int(e["b"])
        if e["family"] not in ("axle", "hinge", "fixed"):
            continue
        if a in (i, j):
            contact[a].setdefault(b, set()).add(int(e["b_conn"]))
        if b in (i, j):
            contact[b].setdefault(a, set()).add(int(e["a_conn"]))
    axis = g.transforms[i, :3, :3] @ hub_axis(g.part_ids[i])
    x, y = g.transforms[[i, j], :3, 3]
    for k in contact[i].keys() & contact[j].keys():
        center = np.mean(box(g.part_ids[k], g.transforms[k]), axis=0)
        if ((x - center) @ axis) * ((y - center) @ axis) < 0 and any(
            a != b for a in contact[i][k] for b in contact[j][k]
        ):
            return True
    return False

"""Certify fixed-world-pose continuations after changing a TRAIN support."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice
from time import monotonic

import bricknet
import numpy as np
from bricknet.core import Part
from bricknet.graph import _make_tree_edge
from bricknet.tree import serialize_tree

from attachments import catalogue, digest, graphs
from checked_io import save
from controller import Assembly, Ledger, check_step
from e2brick_plus.decisions import graph_payload
from e2brick_plus.forest_geometry import edge_keys
from e2brick_plus.thesis_physics import check
from stage11_enroll import OUT, Registry

IDENTITY = np.eye(3)
FAMILY_LIMIT = 256
ALTERNATIVES = 16


def native_actions(graph, i, j, k, edge_ij, edge_jk):
    parts = tuple(Part(graph.part_ids[n], graph.colors[n]) for n in (i, j, k))
    first = _make_tree_edge(edge_ij, 0, 1, int(edge_ij["a"]) == i, graph.part_ids)
    second = _make_tree_edge(edge_jk, 1, 2, int(edge_jk["a"]) == j, graph.part_ids)
    lines = serialize_tree(bricknet.Tree(parts, (first, second))).splitlines(keepends=True)
    if len(lines) != 5:
        raise ValueError("Expected exactly three native parts in the counterfactual")
    return lines[0], "".join(lines[1:3]), "".join(lines[3:5])


def triplets(graph):
    adjacent = defaultdict(dict)
    for edge in graph.edges:
        a, b = int(edge["a"]), int(edge["b"])
        adjacent[a].setdefault(b, edge)
        adjacent[b].setdefault(a, edge)
    for j, neighbors in sorted(adjacent.items()):
        for i, ij in sorted(neighbors.items()):
            for k, jk in sorted(neighbors.items()):
                if i != k and k not in adjacent[i]:
                    yield i, j, k, ij, jk


def append_fixed(state, target, budget):
    graph = state.graph
    budget["fixed_pose_geometry_calls"] += 1
    pending = replace(graph, part_ids=(*graph.part_ids, target.part_ids[-1]),
                      colors=(*graph.colors, target.colors[-1]),
                      transforms=np.concatenate((graph.transforms, target.transforms[-1:])))
    result = bricknet.parse_ldr(bricknet.graph_to_ldr(pending))
    if (result.part_ids != pending.part_ids or result.colors != pending.colors
            or not np.allclose(result.transforms, pending.transforms, rtol=0, atol=1e-6)
            or not edge_keys(graph) <= edge_keys(result)
            or not any({int(e["a"]), int(e["b"])} == {1, 2} for e in result.edges)):
        budget["no_fixed_target_contact"] += 1
        return None, None
    result = replace(result, transforms=pending.transforms)
    budget["fixed_pose_load_checks"] += 1
    verdict = check(result)
    budget["fixed_pose_" + verdict["status"]] += 1
    return result, dict(status=verdict["status"], reason=verdict["reason"],
                        input_sha256=verdict["input_sha256"])


def mine(fit_families):
    registry = Registry()
    chosen = sorted((g for g in fit_families if registry.full(g)),
                    key=lambda g: digest("physbrick-w1-counterfactual/" + g))[:FAMILY_LIMIT]
    started = monotonic()
    ledger = Ledger(float("inf"))
    budget = Counter()
    pairs = []
    for row, graph in graphs((registry.rows[g] for g in chosen), registry.arrays):
        budget["families"] += 1
        site = next(triplets(graph), None)
        if site is None:
            continue
        i, j, k, ij, jk = site
        try:
            actions = native_actions(graph, i, j, k, ij, jk)
        except (ValueError, KeyError, IndexError):
            budget["native_encoding_failed"] += 1
            continue
        a, ar = check_step(Assembly(), actions[0], IDENTITY, ledger)
        if a is None:
            continue
        b, br = check_step(a, actions[1], IDENTITY, ledger)
        if b is None:
            continue
        c, cr = check_step(b, actions[2], IDENTITY, ledger)
        if c is None:
            continue
        declaration, _, old = actions[1].partition("\n")
        for command in islice(catalogue(graph.part_ids[i], graph.part_ids[j]), ALTERNATIVES):
            action = declaration + "\na " + command + "\n"
            if action == actions[1]:
                continue
            support, sr = check_step(a, action, IDENTITY, ledger)
            if support is None or np.allclose(support.graph.transforms[-1], b.graph.transforms[-1], atol=1e-6):
                continue
            endpoint, failure = append_fixed(support, c.graph, budget)
            if failure is None or (failure["status"], failure["reason"]) != ("FAIL", "equilibrium_infeasible"):
                continue
            pairs.append(dict(bucket="delayed_load", family=row["group_id"], source="offline_fixed_target",
                              prefix=a.text, rotation=IDENTITY.tolist(), root_receipt=ar,
                              positive=dict(support=br, continuation=cr, graph=graph_payload(c.graph)),
                              negative=dict(support=sr, continuation=failure, graph=graph_payload(endpoint))))
            break
    stats = dict(calls=ledger.placements + budget["fixed_pose_geometry_calls"],
                 geometry=ledger.geometry_calls + budget["fixed_pose_geometry_calls"],
                 load_checks=ledger.checks + budget["fixed_pose_load_checks"],
                 seconds=monotonic() - started, pairs=len(pairs), details=budget,
                 cap=dict(families=FAMILY_LIMIT, alternatives_per_family=ALTERNATIVES))
    save(OUT / "stage14_yield/offline_counterfactuals.json", dict(stats=stats, pairs=pairs))
    return pairs, stats

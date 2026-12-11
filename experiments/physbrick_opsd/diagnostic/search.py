"""Diagnostic search variants. The campaign controller stays on its normal entry point."""

from collections import Counter, deque
from itertools import islice
from statistics import mean
from time import monotonic

import bricknet
import numpy as np
from bricknet.graph import _adjacency, _build_tree

from e2brick_plus.opsd.config import FRAMES
from e2brick_plus.opsd.controller import (
    OPSDLedger,
    _gate_candidate,
    _run_lookahead,
    seed_for,
)
from e2brick_plus.opsd.geometry import AssemblyState, DEFAULT_RESOURCES


def try_action(state, action, frame, ledger, profile):
    return _gate_candidate(state, action, frame, ledger, profile, DEFAULT_RESOURCES, Counter())


def costs(ledger):
    return {key: getattr(ledger, key) for key in (
        "draws", "placements", "checks", "geometry_calls", "model_calls", "vetoes",
        "backtracks", "rescue_commits", "decoder_seconds", "check_seconds",
    )}


def ranked_offers(batch, witness):
    """Length-normalized likelihood ranks actual moves; EOS has its own decision."""
    offers = {}
    if witness:
        offers[witness["action"]] = witness
    for row in batch:
        if row["complete"] and not row["eos"]:
            offers[row["text"]] = {**row, "action": row["text"]}
    return sorted(offers.values(), key=lambda row: -mean(row["ref_token_logps"]))


def fixed_search(caption, proposer, cfg, seed, profile, rescue, *, ledger=None, root_frames=FRAMES, features=None):
    if ledger is None:
        ledger = OPSDLedger(monotonic() + cfg.seconds, cfg)
    state = AssemblyState()
    deepest = state
    witness = None
    stack = []
    excluded = {}
    events = []
    stop = "budget"

    def continuation(next_state):
        result = _run_lookahead(proposer, caption, next_state, seed, ledger, profile,
                                DEFAULT_RESOURCES, Counter())
        children = [d for d in result["drafts"] if d["accepted"] and not d["eos"]]
        best = max(children, key=lambda d: mean(d["ref_token_logps"]), default=None)
        # An EOS witness needs a majority rather than a single lucky draw.
        drafts = result["drafts"]
        majority_eos = sum(d["eos"] for d in drafts) > len(drafts) / 2
        eligible_eos = next_state.depth >= cfg.min_eos_parts and majority_eos
        unknown = result.get("budget_exhausted") or any(d.get("geometry") == "budget" for d in drafts)
        return bool(result["any_pass"] or eligible_eos or unknown), best

    def placement(action, frame):
        candidate, verdict = try_action(state, action, frame, ledger, profile)
        if candidate is not None and features is not None and not features.preserves_contacts(state, candidate, profile, ledger):
            return None, {**verdict, "geometry": "wheel_support_guard"}
        return candidate, verdict

    while ledger.available() and state.depth < cfg.depth_limit:
        cached = witness
        witness = None
        tag = "step" if state.depth else "root"
        width = min(cfg.step_width if state.depth else cfg.root_width, ledger.draw_limit_remaining())
        batch = []
        if width:
            start = monotonic()
            step_seed = seed_for(f"{seed}/{tag}/{state.frame}/{state.depth}", caption + "\n" + state.text)
            batch = proposer(caption, state.frame, state.text, step_seed, width, state.depth)
            ledger.draws += len(batch)
            ledger.model_calls += 1
            ledger.decoder_seconds += monotonic() - start
        if (state.depth >= cfg.min_eos_parts and batch and
                sum(row["eos"] for row in batch) > len(batch) / 2):
            stop = "eos"
            deepest = state
            break
        offers = ranked_offers(batch, cached)
        blocked = excluded.setdefault(state.text, set())
        event = {"depth": state.depth, "frame": state.frame, "cached": (cached or {}).get("action"),
                 "attempts": []}
        if features is not None:
            event["feature_state"] = features.snapshot(state)
        events.append(event)
        choice = fallback = None
        if features is not None:
            attempted = {action for action, _ in blocked}
            for action in features.actions(state, rescue, attempted):
                for frame in ((state.frame,) if state.depth else root_frames):
                    if (action, frame) in blocked or not ledger.available():
                        continue
                    nxt, verdict = placement(action, frame)
                    trial = {"deferred": action, "frame": frame, "geometry": verdict["geometry"],
                             "mechanics": verdict.get("load", {}).get("opsd_reason")}
                    event["attempts"].append(trial)
                    if nxt is not None and features.progress(state, nxt):
                        choice = (action, nxt, None)
                        break
                if choice or not ledger.available():
                    break
        for item in offers:
            if choice or not ledger.available():
                break
            for frame in ((state.frame,) if state.depth else root_frames):
                if (item["action"], frame) in blocked or not ledger.available():
                    continue
                nxt, verdict = placement(item["action"], frame)
                trial = {"action": item["action"], "frame": frame,
                         "logp_per_token": mean(item["ref_token_logps"]),
                         "geometry": verdict["geometry"],
                         "mechanics": verdict.get("load", {}).get("opsd_reason")}
                event["attempts"].append(trial)
                if nxt is None:
                    if features is not None:
                        features.defer(item["action"])
                    continue
                eligible, child = continuation(nxt)
                trial["continuation"] = eligible
                trial["witness"] = (child or {}).get("action")
                if eligible:
                    choice = (item["action"], nxt, child)
                    break
                ledger.vetoes += 1
                if features is not None:
                    features.defer(item["action"])
                if not state.depth and fallback is None:
                    fallback = (item["action"], nxt, child)

        if choice is None and not state.depth and fallback is not None:
            choice = fallback
            event["root_fallback"] = True
        if choice is None and state.depth and ledger.available():
            declarations = dict.fromkeys(item["action"].splitlines()[0] + "\n" for item in offers)
            attempted = {item["action"] for item in offers} | {a for a, _ in blocked}
            for declaration in declarations:
                for action in islice(rescue.candidate_actions(state, declaration, exclude=attempted),
                                     cfg.rescue_screen_cap):
                    if not ledger.available():
                        break
                    attempted.add(action)
                    nxt, verdict = placement(action, state.frame)
                    event["attempts"].append({"rescue": action, "geometry": verdict["geometry"],
                                              "mechanics": verdict.get("load", {}).get("opsd_reason")})
                    if nxt is not None:
                        eligible, child = continuation(nxt)
                        if eligible:
                            ledger.rescue_commits += 1
                            choice = (action, nxt, child)
                            break
                        ledger.vetoes += 1
                if choice is not None or not ledger.available():
                    break
        if choice is None:
            if stack and ledger.available() and ledger.backtracks < cfg.max_backtracks and batch:
                state, action, frame = stack.pop()
                excluded.setdefault(state.text, set()).add((action, frame))
                ledger.backtracks += 1
                continue
            stop = "candidate_pool_exhausted" if ledger.available() and width else "budget"
            break
        action, nxt, witness = choice
        event["chosen"] = action
        event["reused_witness"] = cached is not None and action == cached["action"]
        stack.append((state, action, nxt.frame))
        state = nxt
        if features is not None:
            features.commit(state, profile, ledger)
        if state.depth >= deepest.depth:
            deepest = state

    if deepest.depth == cfg.depth_limit:
        stop = "part_limit"
    return deepest, {**costs(ledger), "stop": stop, "trace": events}


def connected_bfs(graph, root):
    adjacent = _adjacency(graph.edges)
    queue = deque([root])
    parents = {}
    seen = {root}
    order = []
    while queue:
        vertex = queue.popleft()
        order.append(vertex)
        for child, edge, forward in adjacent.get(vertex, []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
                parents[child] = (vertex, edge, forward)
    return tuple(order), parents


def same_pose(a, b):
    a = np.linalg.inv(a[0]) @ a
    b = np.linalg.inv(b[0]) @ b
    return np.allclose(a[:, :3, :3], b[:, :3, :3], atol=1e-5, rtol=0) and np.allclose(
        a[:, :3, 3], b[:, :3, 3], atol=1e-3, rtol=0,
    )


def design_order(target, ledger, profile, attempts, *, complete=None, deferred_parts=()):
    """Try breadth-first orders of one fixed design, retaining its exact relative poses."""
    orders = [connected_bfs(target.graph, root) for root in range(target.depth)]
    graph = target.graph
    if complete is not None:
        # Use the program itself for this order even when an endpoint has several incidental edges.
        native = tuple(range(target.depth))
        deferred = set(deferred_parts)
        if deferred:
            for index, (order, tree) in enumerate(orders):
                pending = list(order)
                scheduled = [pending.pop(0)]
                while pending:
                    available = [i for i in pending if tree[i][0] in scheduled]
                    nxt = min(available, key=lambda i: i in deferred)
                    pending.remove(nxt)
                    scheduled.append(nxt)
                orders[index] = (tuple(scheduled), tree)
        orders = [(native, {}), *((order, tree) for order, tree in orders if order != native)]
    frames = (target.frame,) + tuple(frame for frame in FRAMES if frame != target.frame)
    for order, parents in orders:
        # Test the proposed frame first, then other gravity directions for this root.
        for frame in frames:
            if len(order) != target.depth or not ledger.available():
                continue
            try:
                code = (target.text if order[0] == 0 and order == tuple(range(target.depth))
                        else bricknet.serialize_tree(_build_tree(graph, order, parents)).strip() + "\n")
            except (IndexError, KeyError, ValueError):
                continue
            lines = code.splitlines(keepends=True)
            if len(lines) != target.depth * 2 - 1:
                continue
            actions = [lines[0]] + ["".join(lines[i:i+2]) for i in range(1, len(lines), 2)]
            state = AssemblyState()
            detail = {"root": order[0], "frame": frame, "order": list(order), "reached": 0, "reason": "budget"}
            attempts.append(detail)
            for action in actions:
                if not ledger.available():
                    break
                nxt, verdict = try_action(state, action, frame, ledger, profile)
                if nxt is None:
                    detail["reason"] = verdict.get("load", {}).get("opsd_reason", verdict["geometry"])
                    break
                selected = order[:nxt.depth]
                if (
                    nxt.graph.part_ids != tuple(graph.part_ids[i] for i in selected) or
                    nxt.graph.colors != tuple(graph.colors[i] for i in selected) or
                    not same_pose(nxt.graph.transforms, graph.transforms[list(selected)])
                ):
                    detail["reason"] = "fixed_pose_mismatch"
                    break
                state = nxt
                detail["reached"] = state.depth
            if state.depth == target.depth:
                if complete is None or complete(state, order):
                    detail["reason"] = "pass"
                    return state
                detail["reason"] = "release_rejected"
    return None

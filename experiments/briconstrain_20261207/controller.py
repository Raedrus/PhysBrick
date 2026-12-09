"""Bounded native text generation and transactional prefix checks."""
from dataclasses import dataclass, field
from itertools import islice
from math import cos, radians, sin
from time import monotonic

import bricknet
import numpy as np

from common import N
from e2brick_plus.thesis_physics import check
from procedure_model import steps
from startup import seed_for
from world import geometry


@dataclass(frozen=True)
class Assembly:
    text: str = ""
    graph: object = None
    shift: object = None
    rotation: object = None
    depth: int = 0


@dataclass(frozen=True)
class Offer:
    actions: tuple[str, ...]
    source: str
    donor: str | None = None
    stop_after: str | None = None


@dataclass(frozen=True)
class CheckedStep:
    parent: Assembly
    state: Assembly
    receipt: dict


@dataclass
class Ledger:
    deadline: float
    placement_limit: int = 48
    check_limit: int = 48
    depth_limit: int = 12
    draw_limit: int = 48
    geometry_limit: int = 512
    queue_limit: int = 4
    mechanics: bool = True
    root_rotation: object = None
    root_select: bool = False
    record_draws: bool = False
    separate_screening: bool = False
    full_slates: bool = False
    placements: int = 0
    checks: int = 0
    draws: int = 0
    model_calls: int = 0
    mask_forwards: int = 0
    decoder_seconds: float = 0
    retrieval_seconds: float = 0
    geometry_calls: int = 0
    events: list = field(default_factory=list)
    menus: list = field(default_factory=list)

    def batch_limit(self):
        remaining = min(self.queue_limit, self.draw_limit - self.draws)
        if not self.full_slates:
            remaining = min(remaining, self.placement_limit - self.placements)
        return remaining

    def available(self):
        return (self.placements < self.placement_limit and self.checks < self.check_limit
                and self.geometry_calls < self.geometry_limit and monotonic() < self.deadline)


def realize(state, action, rotation):
    tree = bricknet.parse_sample(state.text + action)
    if tree.error or len(tree.tree.parts) != state.depth + 1:
        return None, "native_parse_or_step_count"
    try:
        graph, shift, reason = geometry(tree.tree, state.graph, state.shift, root_rotation=rotation)
    except (KeyError, FileNotFoundError):
        return None, "missing_geometry"
    if graph is None:
        return None, reason
    return Assembly(state.text + action, graph, shift, rotation, state.depth + 1), reason


def check_step(state, action, rotation, ledger, *, mechanics=True, prepared=None):
    if prepared is None:
        ledger.placements += 1
        ledger.geometry_calls += 1
        candidate, reason = realize(state, action, rotation)
    else:
        candidate, reason = prepared, "PASS"
        if ledger.separate_screening:
            ledger.placements += 1
    event = {"action": action, "geometry": reason, "accepted": False}
    if candidate is None:
        return None, event
    if mechanics:
        ledger.checks += 1
        started = monotonic()
        verdict = check(candidate.graph)
        event["load"] = {k: verdict[k] for k in (
            "status", "reason", "input_sha256", "connection_loads", "solver_status"
        ) if k in verdict}
        physics = verdict.get("physics", {})
        event["load"].update({k: physics[k] for k in (
            "minimum_capacity_multiplier", "dimensionless_margin", "force_residual_n",
            "torque_residual_nm", "inequality_violation", "solver_calls",
        ) if k in physics})
        if "minimum_capacity_multiplier" not in event["load"]:
            multiplier = physics.get("connector_load", {}).get("minimum_capacity_multiplier")
            if multiplier is not None:
                event["load"]["minimum_capacity_multiplier"] = multiplier
        event["load"]["check_seconds"] = monotonic() - started
        if verdict["status"] != "PASS":
            return None, event
    event["accepted"] = True
    return candidate, event


def trial(state, offer, rotation, ledger, mechanics=True, prepared=None):
    event = {"source": offer.source, "actions": list(offer.actions), "steps": [], "committed": False}
    if offer.donor is not None:
        event["donor"] = offer.donor
    ledger.events.append(event)
    if state.depth + len(offer.actions) > ledger.depth_limit or not offer.actions:
        event["stop"] = "part_limit_or_empty"
        return None
    temporary = state
    ready = prepared if isinstance(prepared, tuple) else (prepared,)
    for i, action in enumerate(offer.actions):
        prepared_step = ready[i] if i < len(ready) else None
        if isinstance(prepared_step, CheckedStep):
            if (prepared_step.parent is not temporary or prepared_step.receipt["action"] != action
                    or prepared_step.state.text != temporary.text + action or not prepared_step.receipt["accepted"]
                    or (mechanics and prepared_step.receipt.get("load", {}).get("status") != "PASS")):
                raise ValueError("Checked prefix does not match this transaction")
            if monotonic() >= ledger.deadline:
                event["stop"] = "budget"
                return None
            event["steps"].append(dict(prepared_step.receipt, reused_check=True))
            temporary = prepared_step.state
            continue
        if (monotonic() >= ledger.deadline or ledger.checks >= ledger.check_limit
                or (not prepared_step and not ledger.available())):
            event["stop"] = "budget"
            return None
        future, verdict = check_step(temporary, action, rotation, ledger, mechanics=mechanics,
                                     prepared=prepared_step)
        event["steps"].append(verdict)
        if future is None:
            return None
        temporary = future
    event["committed"] = True
    return temporary


def sample_batch(proposer, caption, state, seed, limit, ledger):
    started = monotonic()
    batch = list(islice(proposer(caption, state, seed, limit), limit))
    ledger.decoder_seconds += monotonic() - started
    ledger.model_calls += 1
    ledger.draws += len(batch)
    if ledger.record_draws:
        ledger.menus.append(dict(mode="proposal_batch", prefix=state.text, width=limit,
                                 draws=[dict(row) for row in batch]))
    return batch


def rotated_start(state, attempts, ledger):
    if not any(row.get("geometry") == "ground_plane_penetration" for row in attempts):
        return None
    actions = [row for row in attempts if row.get("source") == "native"]
    empty = Assembly()
    for angle in (90, 180, 270):
        if not ledger.available():
            break
        c, s = cos(radians(angle)), sin(radians(angle))
        rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        root, receipt = check_step(empty, state.text, rotation, ledger, mechanics=ledger.mechanics)
        probe = dict(mode="root_frame", prefix=state.text, angle=angle, root=receipt, attempts=[])
        ledger.menus.append(probe)
        if root is None:
            continue
        for row in actions:
            if not ledger.available():
                break
            action = row["action"]
            child, verdict = check_step(root, action, rotation, ledger, mechanics=ledger.mechanics)
            probe["attempts"].append(dict(verdict, rank=row["rank"]))
            if child is not None:
                offer = Offer((state.text, action), "rotated_start")
                return offer, (CheckedStep(empty, root, receipt), CheckedStep(root, child, verdict))
    return None


def replay(program, rotation=None, *, mechanics=True):
    rotation = np.eye(3) if rotation is None else rotation
    state = Assembly()
    receipts = []
    ledger = Ledger(float("inf"), depth_limit=1_000_000)
    for action in steps(program):
        state, event = check_step(state, action, rotation, ledger, mechanics=mechanics)
        receipts.append(event)
        if state is None:
            break
    return state, receipts


def generate(caption, proposer, *, prefix="", rotation=None, policy=None, seed=0,
             mechanics=True, seconds=120, depth_limit=12, placement_limit=48,
             check_limit=48, draw_limit=48, geometry_limit=512, queue_limit=4,
             pending_requirement=None, root_select=False, record_draws=False, separate_screening=False,
             full_slates=False, root_queue_limit=None):
    if root_select and (not policy or prefix or (rotation is not None and not np.array_equal(rotation, np.eye(3)))):
        raise ValueError("Root selection requires an identity-frame, empty-start policy")
    start = monotonic()
    ledger = Ledger(start + seconds, depth_limit=depth_limit, placement_limit=placement_limit,
                    check_limit=check_limit, draw_limit=draw_limit, geometry_limit=geometry_limit,
                    queue_limit=queue_limit, mechanics=mechanics, root_rotation=rotation,
                    root_select=root_select, record_draws=record_draws, separate_screening=separate_screening,
                    full_slates=full_slates)
    state, supplied = replay(prefix, rotation, mechanics=mechanics)
    if state is None:
        raise ValueError("Supplied prefix failed replay")
    stop = "budget"
    while state.depth < ledger.depth_limit and ledger.available():
        limit = ledger.batch_limit()
        if root_queue_limit is not None and state.depth == 0:
            limit = min(root_queue_limit, ledger.draw_limit - ledger.draws)
        if limit <= 0:
            break
        batch = sample_batch(proposer, caption, state, seed, limit, ledger)
        if (batch and batch[0].get("eos") and state.depth > 0
                and not (pending_requirement and pending_requirement(caption, state))):
            stop = "eos"
            break
        if policy is None:
            offers = [(Offer((row["text"],), "native"), None) for row in batch if row["complete"]]
        else:
            offers = policy(caption, state, batch, ledger)
        for offer, prepared in islice(offers, limit):
            direction = state.rotation if state.depth else (np.eye(3) if rotation is None else rotation)
            parent = state
            if offer.source == "rotated_start":
                if not root_select or state.depth != 1 or offer.actions[0] != state.text:
                    raise ValueError("Rotated start must replace the checked identity root")
                parent, direction = prepared[0].parent, prepared[0].state.rotation
            outcome = trial(parent, offer, direction, ledger, mechanics=mechanics, prepared=prepared)
            if offer.source == "rotated_start":
                ledger.events[-1]["rotation"] = direction.tolist()
            if outcome is not None:
                state = outcome
                break
        else:
            stop = "candidate_pool_exhausted" if ledger.available() else "budget"
            break
        if offer.stop_after:
            stop = offer.stop_after
            break
    if state.depth == ledger.depth_limit:
        stop = "part_limit"
    report = dict(program=state.text, depth=state.depth, stop=stop, seconds=monotonic() - start,
                  rotation=None if state.rotation is None else state.rotation.tolist(), supplied=supplied,
                  placements=ledger.placements, checks=ledger.checks, draws=ledger.draws,
                  geometry_calls=ledger.geometry_calls, model_calls=ledger.model_calls,
                  mask_forwards=ledger.mask_forwards, decoder_seconds=ledger.decoder_seconds,
                  retrieval_seconds=ledger.retrieval_seconds,
                  trace=ledger.events, menus=ledger.menus)
    if separate_screening:
        report["separate_screening"] = True
    if record_draws:
        report["placement_budget_exhausted"] = ledger.placements >= placement_limit
    return state, report


def model_proposer(model, tokenizer):
    def propose(caption, state, seed, limit):
        return N.proposals(model, tokenizer, caption, state.text,
                           seed_for(f"{seed}/{caption}", state.text), width=limit)
    return propose

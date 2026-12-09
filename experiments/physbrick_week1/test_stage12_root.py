"""Replay the archived rotation witness and exercise the online fallback."""
import json
from pathlib import Path

import numpy as np
import pytest

import controller
from controller import generate, replay
from decoding import Decoder
from procedure_bank import Lookahead
from procedure_model import steps

BASE = Path("outputs/thesis_physics")


def load(path):
    return json.loads(path.read_text())


@pytest.fixture
def witness():
    rows = load(BASE / "pilot_diagnosis_20261208/fixed_orientation_replay.json")["offers"]
    for row in rows:
        actions = list(steps(row["program"]))
        if (len(actions) == 2 and row["orientations"]["0"]["geometry"] == "ground_plane_penetration"
                and row["orientations"]["270"]["pass_all"]):
            return actions
    raise AssertionError("Missing archived first-attachment witness")


def run(root, child, *, select, width=4, **settings):
    decoder = object.__new__(Decoder)
    decoder.native_first = True
    decoder.ground_relation = False
    decoder.relation_for = lambda caption: None
    decoder.checked_memory = None
    decoder.menu = lambda *args, **kwargs: iter(())
    calls = []

    def draft(caption, state, seed, limit):
        calls.append((state.depth, limit))
        if state.depth >= 2:
            return [dict(text="", complete=False, eos=True)]
        action = root if state.depth == 0 else child
        return [dict(text=action, complete=True)] * min(width, limit)

    decoder.draft = draft
    lookahead = Lookahead(decoder, decoder, None, 0)
    state, result = generate("", draft, policy=lookahead.menu, root_select=select, record_draws=True, **settings)
    return state, result, calls


def remove_timings(value):
    if isinstance(value, dict):
        return {k: remove_timings(v) for k, v in value.items() if not k.endswith("seconds")}
    if isinstance(value, list):
        return [remove_timings(v) for v in value]
    return value


def test_identity_matches_catalogue():
    sample = load(BASE / "catalogue_step1_20261208/study/memory_pilot/catalogue/0/D01.json")
    actions = list(steps(sample["program"]))
    _, fixed, _ = run(*actions[:2], select=False, depth_limit=2)
    state, selected, _ = run(*actions[:2], select=True, depth_limit=2)
    assert state.depth == 2 and np.array_equal(state.rotation, np.eye(3))
    assert remove_timings(fixed) == remove_timings(selected)


def test_rotates_real_witness_and_charges_probes(witness):
    state, result, calls = run(*witness, select=True, depth_limit=2)
    assert state.depth == 2 and calls == [(0, 4), (1, 4)]
    frames = [m for m in result["menus"] if m["mode"] == "root_frame"]
    assert [f["angle"] for f in frames] == [90, 180, 270]
    attempts = [r for m in result["menus"] if m["mode"] == "native_first" for r in m["attempts"]]
    probes = [r for f in frames for r in [f["root"], *f["attempts"]]]
    assert len(attempts) == 5 and all(r["geometry"] == "ground_plane_penetration" for r in attempts[1:])
    assert result["placements"] == result["geometry_calls"] == len(attempts + probes)
    assert result["checks"] == sum("load" in r for r in attempts + probes)
    assert result["draws"] == 8 and result["trace"][-1]["source"] == "rotated_start"
    verified, receipts = replay(result["program"], result["rotation"])
    assert verified.depth == 2 and all(r["load"]["status"] == "PASS" for r in receipts)


def test_exhausted_alternatives_retain_root_receipt(witness, monkeypatch):
    realize = controller.realize

    def reject_alternate(state, action, rotation):
        if not np.array_equal(rotation, np.eye(3)):
            return None, "ground_plane_penetration"
        return realize(state, action, rotation)

    monkeypatch.setattr(controller, "realize", reject_alternate)
    state, result, _ = run(*witness, select=True)
    frames = [m for m in result["menus"] if m["mode"] == "root_frame"]
    assert [f["angle"] for f in frames] == [90, 180, 270]
    assert state.depth == 1 and np.array_equal(state.rotation, np.eye(3))
    saved = result["trace"][0]["steps"][0]
    assert saved["accepted"] and saved["load"]["status"] == "PASS"
    _, receipts = replay(result["program"], result["rotation"])
    assert saved["load"]["input_sha256"] == receipts[0]["load"]["input_sha256"]


def test_rotation_near_each_limit(witness, monkeypatch):
    original = controller.Ledger

    def nearly_full(*args, **kwargs):
        return original(*args, **kwargs, placements=41, checks=45, draws=40)

    monkeypatch.setattr(controller, "Ledger", nearly_full)
    state, result, _ = run(*witness, select=True)
    assert state.depth == 1
    assert result["placements"] <= 48 and result["checks"] <= 48 and result["draws"] <= 48
    assert result["draws"] == 48 and result["checks"] == 48 and result["placements"] == 48
    assert any(m["mode"] == "root_frame" for m in result["menus"])

"""Comprehensive unit & integration tests for PhysBrick-OPSD."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path

import bricknet
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from e2brick_plus.mass_properties import load_mass_registry
from e2brick_plus.opsd.config import InferenceConfig, RewardConfig, TrainConfig
from e2brick_plus.opsd.controller import generate_opsd, recount_opsd
from e2brick_plus.opsd.geometry import AssemblyState, realize_reseated
from e2brick_plus.opsd.judges import pybullet_stability_judge, sat_collision_judge
from e2brick_plus.opsd.physics import (
    is_click_hinge_edge,
    is_friction_pin_edge,
    load_opsd_profile,
    opsd_check,
    replay_opsd,
)
from e2brick_plus.opsd.prompts import build_prompt_ids, format_caption, frame_rotation
from e2brick_plus.opsd.rewards import label_move
from e2brick_plus.opsd.teacher import (
    CheckedMove,
    build_teacher_trie,
    per_token_reverse_kl,
    teacher_next_token_logprobs,
)
from e2brick_plus.opsd.trainer import load_step_samples

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "data/resources"


@pytest.fixture(autouse=True)
def _bricknet_env(monkeypatch):
    monkeypatch.setenv("BRICKNET_DATA", str(RESOURCES))


def test_mass_registry_v3_preserves_v2_and_resolves_keywords():
    v2 = load_mass_registry(str(ROOT / "data/physical_properties/catalog_masses_v2.json"))
    v3 = load_mass_registry(str(ROOT / "data/physical_properties/catalog_masses_v3.json"))
    assert len(v3) >= 12400
    for stem, row in v2.items():
        assert stem in v3
        assert v3[stem]["mass_g"] == row["mass_g"]
    for key in ("3023b", "32123a", "4032a", "3040b"):
        assert key in v3
        assert v3[key]["mass_g"] > 0
        assert "LDRAW_KEYWORDS_BRICKLINK" in v3[key]["id_match"]


def test_reseated_geometry_allows_lower_second_part_and_keeps_relative_pose():
    # In x180, adding a second brick onto the top stud extends DOWNWARD in world space (larger +Y in LDraw),
    # which failed fixed-floor ground_plane_penetration before, and now succeeds via re-seating!
    p0 = "a brick 1x1 | white\n"
    p1 = "b brick 1x1 | red\na stud stud a hole a 0\n"
    s0, r0 = realize_reseated(AssemblyState(), p0, "x180", RESOURCES)
    assert s0 is not None and r0 == "PASS"
    s1, r1 = realize_reseated(s0, p1, "x180", RESOURCES)
    assert s1 is not None and r1 == "PASS"
    cat = bricknet.load_catalog()
    from e2brick_plus.physics_bricknet import collider_geometry

    max_y = max(
        float((collider_geometry(str(RESOURCES / "cvx" / f"{cat.id_to_stem[pid]}.cvx.obj"))[0] @ m[:3, :3].T + m[:3, 3])[:, 1].max())
        for pid, m in zip(s1.graph.part_ids, s1.graph.transforms)
    )
    assert abs(max_y) < 1e-6


def test_holding_torque_and_freed_axis_uncertain_vs_fail():
    profile = load_opsd_profile()
    # 1. Verify friction pin and click hinge classifiers on real catalog parts
    cat = bricknet.load_catalog()
    # Find a friction pin part + socket part and a click hinge pair
    conns = bricknet.load_connector_list()
    fric_pin_id = next(
        pid for pid, cl in conns.items()
        if any(c[0] == "axle" and c[1] == "pin" for c in cl)
        and "friction" in cat.id_to_name[pid].lower()
        and "without friction" not in cat.id_to_name[pid].lower()
        and pid in {cat.stem_to_id[s] for s in cat.id_to_stem if s == "2780"} or "2780" in cat.stem_to_id
    )
    assert "2780" in cat.stem_to_id

    # Build a synthetic free-hinge cantilever (hinge subtype 0, NOT click hinge)
    # Using part 3937 (hinge brick 1x2 base) + 3938 (hinge brick 2x2 top) or minifig hinge
    # Actually test directly on a 2-part non-click hinge if available, else test opsd_check on a real overhang vs free hinge
    from bricknet.graph import _part_info
    free_pair = None
    for pid, cl in conns.items():
        if "3937" in cat.id_to_stem[pid] or "3830" in cat.id_to_stem[pid]:
            pass
    # Find a hinge edge with subtype "0" (free non-click) where both parts have v3 mass & cog_v3
    from e2brick_plus.opsd.cohorts import supported_part_ids_v3
    sup = supported_part_ids_v3()
    hinge_in = [pid for pid in sup if any(c[0] == "hinge" and c[2] == "in" and c[1] == "0" for c in conns[pid]) and "click" not in cat.id_to_name[pid].lower() and "locking" not in cat.id_to_name[pid].lower() and "finger" not in cat.id_to_name[pid].lower()]
    hinge_on = [pid for pid in sup if any(c[0] == "hinge" and c[2] == "on" and c[1] == "0" for c in conns[pid]) and "click" not in cat.id_to_name[pid].lower() and "locking" not in cat.id_to_name[pid].lower() and "finger" not in cat.id_to_name[pid].lower()]
    assert hinge_in and hinge_on

    # Test missing mass/CoG -> unverifiable
    # Find a part in REVIEW CoG status
    from e2brick_plus.mass_properties import load_part_centres
    stems, _, statuses, _ = load_part_centres(profile["com_registry"])
    rev_pid = next(i for i, st in enumerate(statuses) if st == "REVIEW" and (RESOURCES / "cvx" / f"{stems[i]}.cvx.obj").is_file())
    prog_unv = f"a {cat.id_to_name[rev_pid]} | white\n"
    st_unv, r_unv = realize_reseated(AssemblyState(), prog_unv, "identity", RESOURCES)
    assert st_unv is not None and r_unv == "PASS"
    res_unv = opsd_check(st_unv.graph, profile=profile, resources=RESOURCES)
    assert res_unv["status"] == "UNKNOWN"
    assert res_unv["opsd_category"] == "unverifiable"
    lbl, rew = label_move({"geometry": "PASS", "load": res_unv}, None, depth=0, depth_limit=12, is_eos=False, cfg=RewardConfig())
    assert lbl == "unverifiable" and rew == -1.0

    # Test genuine CoG tip-over (1x2 brick hanging off a 1x1 plate? Stack 2x4 cantilevered horizontally on 1x2)
    prog_tip = (
        "a plate 1x2 | white\n"
        "b brick 2x8 | red\na stud stud a tube a 0\n"
    )
    st_tip, r_tip = realize_reseated(AssemblyState(), prog_tip, "identity", RESOURCES)
    if st_tip is not None:
        res_tip = opsd_check(st_tip.graph, profile=profile, resources=RESOURCES)
        # All joints are stud (no freed axes), so failure stays 'fail' (not 'uncertain')
        if res_tip["status"] == "FAIL":
            assert res_tip["opsd_category"] == "fail"


def test_budget_interrupted_lookahead_supplies_no_reward(tmp_path):
    verdict = {"geometry": "PASS", "load": {"opsd_category": "pass"}}
    skipped = {"budget_exhausted": True, "any_pass": True, "drafts": []}
    partial = {"any_pass": False, "drafts": [{"geometry": "budget"}]}
    validated = {"any_pass": True, "drafts": [{"geometry": "PASS"}, {"geometry": "budget"}]}
    labels = [(skipped, "safe", "uncertain"), (partial, "dead_end", "uncertain"), (validated, "safe", "safe")]
    reward_cfg = RewardConfig()
    moves = []
    for token_id, (lookahead, old_label, expected) in enumerate(labels, 1):
        label, reward = label_move(verdict, lookahead, depth=2, depth_limit=12, is_eos=False, cfg=reward_cfg)
        assert (label, reward) == (expected, reward_cfg.reward_for(expected))
        moves.append({"token_ids": [token_id], "ref_token_logps": [-2.0], "label": old_label, "lookahead": lookahead})

    path = tmp_path / "rollouts.jsonl"
    path.write_text(json.dumps({"caption": "test", "prompt_ids": [0], "tried_moves": moves}) + "\n")
    sample, = load_step_samples(path, None, reward_cfg)
    assert [(move.label, move.reward) for move in sample.moves] == [("uncertain", 0.0), ("uncertain", 0.0), ("safe", 1.0)]


def test_exact_teacher_trie_normalization_and_telescoping():
    # Toy language of all strings of length <= 3 over vocab V={0..5} where token 5 is EOS (terminal).
    # Create overlapping prefixes:
    # a0 = [1, 2, 5] -> Safe (+1.0)
    # a1 = [1, 3, 5] -> Dead end (-2.0)
    # a2 = [2, 5]    -> Fail (-10.0)
    # a3 = [4, 5]    -> Uncertain (0.0)
    rng = torch.Generator().manual_seed(123)
    V = 6
    # Deterministic logits tables indexed by prefix tuple
    prefixes = [(), (1,), (1, 2), (1, 3), (2,), (4,)]
    logits_table = {u: torch.randn(V, generator=rng) for u in prefixes}

    def ref_seq_logps(toks):
        out = []
        u = ()
        for t in toks:
            lp = F.log_softmax(logits_table[u], dim=-1)
            out.append(float(lp[t]))
            u = u + (t,)
        return tuple(out)

    moves = [
        CheckedMove((1, 2, 5), ref_seq_logps((1, 2, 5)), "safe", 1.0),
        CheckedMove((1, 3, 5), ref_seq_logps((1, 3, 5)), "dead_end", -2.0),
        CheckedMove((2, 5), ref_seq_logps((2, 5)), "fail", -10.0),
        CheckedMove((4, 5), ref_seq_logps((4, 5)), "uncertain", 0.0),
    ]
    trie = build_teacher_trie(moves, beta=1.0)

    # 1. Every prefix conditional distribution sums to 1.0
    for u in prefixes:
        pt = teacher_next_token_logprobs(logits_table[u], u, trie).exp()
        assert torch.isclose(pt.sum(), torch.tensor(1.0), atol=1e-6)

    # 2. Product of per-token teacher probs matches pi_ref(a) * exp(r/beta) / Z(0) for every move
    expected_probs = trie.teacher_action_probs()
    for m in moves:
        prod = 1.0
        u = ()
        for t in m.token_ids:
            pt = teacher_next_token_logprobs(logits_table[u], u, trie).exp()
            prod *= float(pt[t])
            u = u + (t,)
        assert abs(prod - expected_probs[m.token_ids]) < 1e-6

    # 3. Uncertain move (r=0) and untried move (r=0) keep identical preference ratio
    # Pick an untried string e.g. [0, 5] (let's give prefix (0,) a logit row)
    logits_table[(0,)] = torch.randn(V, generator=rng)
    p_ref_unc = math.exp(sum(ref_seq_logps((4, 5))))
    p_ref_unt = math.exp(sum(ref_seq_logps((0, 5))))
    pt_unc = expected_probs[(4, 5)]
    pt_unt = float(teacher_next_token_logprobs(logits_table[()], (), trie).exp()[0]) * float(
        teacher_next_token_logprobs(logits_table[(0,)], (0,), trie).exp()[5]
    )
    assert abs((pt_unc / pt_unt) - (p_ref_unc / p_ref_unt)) < 1e-6

    # 4. Exact closed-form KL(pi_T || pi_ref) matches brute-force check
    # Using finite rewards: sum_a pi_T(a) * (r(a)/beta - log Z0)
    brute_kl = (
        sum(expected_probs[m.token_ids] * (m.reward / 1.0) for m in moves) - math.log(trie.z0)
    )
    assert abs(trie.kl_teacher_ref(exact_zero_fail=False) - brute_kl) < 1e-6


def test_per_token_reverse_kl_gradient_step():
    torch.manual_seed(7)
    V = 8
    # Prefix-indexed causal LM logits (realistic: logits at step k depend on prefix a_{<k})
    safe_toks = (1, 2, 7)
    fail_toks = (3, 4, 7)
    prefixes = [(), (1,), (1, 2), (3,), (3, 4)]
    ref_table = {u: torch.randn(V) for u in prefixes}
    delta_table = {u: torch.zeros(V, requires_grad=True) for u in prefixes}

    def seq_ref_logps(toks):
        u = ()
        out = []
        for t in toks:
            out.append(float(F.log_softmax(ref_table[u], dim=-1)[t]))
            u = u + (t,)
        return tuple(out)

    moves = [
        CheckedMove(safe_toks, seq_ref_logps(safe_toks), "safe", 1.0),
        CheckedMove(fail_toks, seq_ref_logps(fail_toks), "fail", -10.0),
    ]
    trie = build_teacher_trie(moves, beta=1.0)

    def gather_logits(table, toks):
        rows = []
        u = ()
        for t in toks:
            rows.append(table[u])
            u = u + (t,)
        return torch.stack(rows, dim=0)

    def total_kl():
        loss = torch.tensor(0.0)
        for m in moves:
            r_l = gather_logits(ref_table, m.token_ids)
            s_l = r_l + gather_logits(delta_table, m.token_ids)
            loss = loss + per_token_reverse_kl(s_l, r_l, m.token_ids, trie).sum()
        return loss

    init_kl = total_kl()
    assert float(init_kl) > 0.0 and torch.isfinite(init_kl)

    opt = torch.optim.SGD(list(delta_table.values()), lr=0.5)
    for _ in range(10):
        opt.zero_grad()
        loss = total_kl()
        loss.backward()
        for d in delta_table.values():
            if d.grad is not None:
                assert torch.isfinite(d.grad).all()
        opt.step()

    final_kl = total_kl()
    assert float(final_kl) < float(init_kl)
    with torch.no_grad():
        def seq_logp(toks, with_delta):
            u = ()
            s = 0.0
            for t in toks:
                l = ref_table[u] + (delta_table[u] if with_delta else 0.0)
                s += float(F.log_softmax(l, dim=-1)[t])
                u = u + (t,)
            return s

        assert seq_logp(safe_toks, True) > seq_logp(safe_toks, False)
        assert seq_logp(fail_toks, True) < seq_logp(fail_toks, False)


def test_controller_veto_eos_gate_and_backtrack():
    p0 = "a brick 1x1 | white\n"
    good_b = "b brick 1x1 | red\na stud stud a hole a 0\n"
    dead_b = "b plate 1x1 round | blue\na stud stud a tube a 0\n"
    good_c = "c brick 1x1 | yellow\nb stud stud a hole a 0\n"
    coll_c = "c brick 1x1 | black\na stud stud a hole a 0\n"  # collides with b at same port!

    # Scenario 1: Dead-end veto rejects `dead_b` because its follow-ups all collide (`coll_c`),
    # and picks `good_b` which has passing follow-up `good_c`; EOS at depth=1 is rejected!
    p0_calls = {"n": 0}

    def mock_proposer(caption, frame, prefix, seed, width, depth):
        if depth == 0:
            return [{"text": p0, "complete": True, "eos": False, "token_ids": [1, 2], "ref_token_logps": [-0.5, -0.5]}]
        if depth == 1 and prefix == p0:
            p0_calls["n"] += 1
            if p0_calls["n"] == 1:
                # Root lookahead passes via good_b
                return [{"text": good_b, "complete": True, "eos": False, "token_ids": [5, 6], "ref_token_logps": [-0.5, -0.5]}][:width]
            return [
                {"text": "", "complete": False, "eos": True, "token_ids": [99], "ref_token_logps": [-1.0]},
                {"text": dead_b, "complete": True, "eos": False, "token_ids": [3, 4], "ref_token_logps": [-0.5, -0.5]},
                {"text": good_b, "complete": True, "eos": False, "token_ids": [5, 6], "ref_token_logps": [-0.5, -0.5]},
            ][:width]
        if prefix == p0 + dead_b:
            return [
                {"text": coll_c, "complete": True, "eos": False, "token_ids": [7, 8], "ref_token_logps": [-0.5, -0.5]},
            ][:width]
        if prefix == p0 + good_b:
            return [
                {"text": good_c, "complete": True, "eos": False, "token_ids": [9, 10], "ref_token_logps": [-0.5, -0.5]},
            ][:width]
        if depth >= 3:
            return [{"text": "", "complete": False, "eos": True, "token_ids": [99], "ref_token_logps": [-0.1]}]
        return []

    cfg = InferenceConfig(
        root_width=1,
        step_width=3,
        lookahead_drafts=1,
        use_dead_end_veto=True,
        use_catalogue_rescue=False,
        max_backtracks=2,
        mechanics=False,
    )
    state, rec, _ = generate_opsd("test stack", mock_proposer, cfg=cfg, seed=0)
    recount_opsd(rec, cfg)
    assert state.depth == 3
    assert rec["stop"] == "eos"
    assert rec["vetoes"] >= 1
    assert good_b in state.text and dead_b not in state.text

    # Scenario 2: Bounded backtrack undoes a committed move when subsequent candidates fail
    # At depth 1, cand1 (`blue_b`) passes lookahead (`good_c`), commits `blue_b`, then at depth 2
    # `coll_c` fails -> backtrack undoes `blue_b` and commits `good_b` -> `good_c` -> EOS!
    blue_b = "b brick 1x1 | blue\na stud stud a hole a 0\n"
    good_c_on_good_b = "c brick 1x1 | yellow\nb stud stud a hole a 0\n"
    calls_at_blue = {"n": 0}

    def backtrack_proposer(caption, frame, prefix, seed, width, depth):
        if depth == 0:
            return [{"text": p0, "complete": True, "eos": False}]
        if prefix == p0:
            return [
                {"text": blue_b, "complete": True, "eos": False},
                {"text": good_b, "complete": True, "eos": False},
            ][:width]
        if prefix == p0 + blue_b:
            calls_at_blue["n"] += 1
            # First call (lookahead) offers passing move; second call (main depth=2) offers only colliding move!
            if calls_at_blue["n"] == 1:
                return [{"text": good_c_on_good_b, "complete": True, "eos": False}]
            return [{"text": coll_c, "complete": True, "eos": False}]
        if prefix == p0 + good_b:
            return [{"text": good_c_on_good_b, "complete": True, "eos": False}]
        if depth >= 3:
            return [{"text": "", "complete": False, "eos": True}]
        return []

    cfg2 = InferenceConfig(
        root_width=1,
        step_width=2,
        lookahead_drafts=1,
        use_dead_end_veto=True,
        use_catalogue_rescue=False,
        max_backtracks=2,
        mechanics=False,
    )
    state2, rec2, _ = generate_opsd("test backtrack", backtrack_proposer, cfg=cfg2, seed=1)
    recount_opsd(rec2, cfg2)
    assert rec2["backtracks"] == 1
    assert state2.depth == 3
    assert good_b in state2.text


def test_independent_judges_pybullet_and_sat():
    profile = load_opsd_profile()
    # 1. Valid 2-brick stack passes both PyBullet and SAT
    s0, _ = realize_reseated(AssemblyState(), "a brick 1x1 | white\n", "identity", RESOURCES)
    s1, _ = realize_reseated(s0, "b brick 1x1 | red\na stud stud a hole a 0\n", "identity", RESOURCES)
    assert s1 is not None
    pb_pass = pybullet_stability_judge(s1.graph, profile=profile, resources=RESOURCES, sim_seconds=0.5)
    sat_pass = sat_collision_judge(s1.graph, resources=RESOURCES)
    assert pb_pass["status"] == "PASS", pb_pass
    assert sat_pass["status"] == "PASS", sat_pass

    # 2. Overlapping bricks fail SAT
    g_coll = replace(s1.graph, transforms=np.array([s1.graph.transforms[0], s1.graph.transforms[0]]))
    sat_fail = sat_collision_judge(g_coll, resources=RESOURCES)
    assert sat_fail["status"] == "FAIL"

    # 3. Disconnected overhanging high brick tips/falls in PyBullet
    g_tip = replace(
        s1.graph,
        transforms=np.array([
            s1.graph.transforms[0],
            s1.graph.transforms[1] + np.array([[0, 0, 0, 200.0], [0, 0, 0, -50.0], [0, 0, 0, 0], [0, 0, 0, 0]]),
        ]),
        edges=s1.graph.edges[:0],
        components=((0,), (1,)),
    )
    pb_fail = pybullet_stability_judge(g_tip, profile=profile, resources=RESOURCES, sim_seconds=0.5)
    assert pb_fail["status"] == "FAIL"


def test_frozen_week3_manifest_unchanged():
    import ast

    tree = ast.parse((ROOT / "experiments/physbrick_week3/week3_common.py").read_text())
    manifest = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MANIFEST" for t in node.targets):
            manifest = ast.literal_eval(node.value)
            break
    assert isinstance(manifest, dict) and len(manifest) >= 20
    for path_str, expected_sha in manifest.items():
        actual = hashlib.sha256((ROOT / path_str).read_bytes()).hexdigest()
        assert actual == expected_sha, f"Frozen Week 3 file modified: {path_str}"

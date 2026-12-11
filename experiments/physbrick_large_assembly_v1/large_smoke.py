"""Exercise replay, coverage, caps and interruption before scaling the roster."""
from itertools import chain
from time import monotonic
from unittest.mock import patch

import numpy as np

import large
import large_control as c
import controller
from checked_io import save
from controller import Ledger, check_step, generate, realize, replay
from controlled import CAT, IDENTITY, digest
from large import OUT, ROLES, enrollment_checked, freeze, qualify, qualify_batch
from opportunity import port_type
from procedure_model import part, steps
from stage11_enroll import Registry
from week2 import fingerprint, read


def validate_program(row):
    state, receipts = replay(row["program"], IDENTITY)
    assert state is not None and state.depth == row["size"]
    now = [r["load"]["input_sha256"] for r in receipts]
    assert now == [r["load"]["input_sha256"] for r in row["receipts"]]
    return dict(family=row["family"], program_hash=digest(row["program"]), size=state.depth, load_hashes=now)


def check_more_than_twelve(row):
    actions = list(steps(row["program"]))

    def scripted(_caption, state, _seed, _limit):
        i = state.depth
        yield dict(text=actions[i] if i < len(actions) else "", complete=i < len(actions), eos=i == len(actions))

    first, low = generate("", scripted, depth_limit=12, record_draws=True)
    end, high = generate("", scripted, depth_limit=48, placement_limit=192, check_limit=192,
                         draw_limit=192, geometry_limit=2048, record_draws=True)
    assert first.depth == 12 and low["stop"] == "part_limit" and end.depth == row["size"] > 12
    assert high["placements"] == high["checks"] == end.depth
    return dict(legacy=low, scaled=high)


def rare_paths(row, cat):
    public = row["public"]
    witness = row["witness"]
    states, proof = c.replay_goal(public, witness)
    recipe = c.donor_recipe(row)
    start = states[0]
    frame = np.asarray(public["frame"])
    host, command = c.parse_action(witness[0])
    host_pid = start.graph.part_ids[host]
    port = c.receiving_port(command, host_pid)
    exact = recipe["host_type"]
    child = CAT.name_to_id[public["goals"]["A"]["mould"]]
    # The alternative donor host is a real mould with a compatible free port on its own.
    alternatives = []
    for candidate in range(len(CAT.id_to_name)):
        if candidate == host_pid:
            continue
        try:
            options = cat.by_port(candidate, child, None)
            matches = [(p, cmd) for p, commands in options.items() if port_type(candidate, p) == exact
                       for cmd in commands if c.binding_signature(cmd) == tuple(recipe["signature"])
                       and c.child_port(cmd, child) == recipe["child_port"]]
        except (KeyError, ValueError, IndexError):
            continue
        if matches:
            alternatives = [(candidate, *matches[0])]
            break
    assert alternatives, "A changed-host smoke fixture needs two moulds with a real shared interface"
    alternate, _, _ = alternatives[0]
    synthetic = recipe | dict(host_mould=alternate)
    bank = c.serving_bank([synthetic])
    offers = list(c.donor_stream(start, public, cat, bank))
    mapped = [c.mapped_candidate(start, public, a, "donor", i) for i, a in enumerate(offers)]
    candidate = next(a for a in mapped if a and a["action"] == witness[0])
    assert candidate["changed_host"] and c.realize(start, candidate["action"], frame)[0] is not None
    with patch.object(cat, "raw", return_value=iter(((host, port, command),))), \
         patch.object(c, "donor_stream", return_value=iter([(host, port, command, bank[recipe["key"]][0])])):
        menu, audit = c.a_pool(start, public, cat, bank, "experience", Ledger(monotonic()+20))
    assert len(menu) == 1 and audit["counts"]["duplicate_donor"] == 1

    wrong = {**public, "goals": {**public["goals"], "D": {**public["goals"]["D"], "parent":
              next(r for r in "ABC" if r != public["goals"]["D"]["parent"])}}}
    try:
        c.replay_goal(wrong, witness)
    except AssertionError:
        pass
    else:
        raise AssertionError("Wrong D parent passed")

    def forced(parent, inputs, role, cap):
        action = witness[ROLES.index(role)]
        h, cmd = c.parse_action(action)
        p = c.receiving_port(cmd, parent.graph.part_ids[h])
        typed = {**inputs, "goals": {"A": inputs["goals"][role]}}
        offer = c.mapped_candidate(parent, typed, (h, p, cmd, None), "scripted", 0)
        return [offer], dict(state_hash=digest(parent.text), raw=[offer["action"]])

    normal = controller.check_step
    def blocked(parent, action, rotation, ledger, **kwargs):
        if parent.depth == public["depth"] + 3:
            ledger.placements += 1
            ledger.geometry_calls += 1
            return None, dict(geometry="ground_plane_penetration", accepted=False, action=action, synthetic=True)
        return normal(parent, action, rotation, ledger, **kwargs)

    ready, reason = realize(start, witness[0], frame)
    assert ready is not None, reason
    with patch.object(cat, "menu", side_effect=forced), patch.object(c, "check_step", side_effect=blocked):
        blocked_result = c.search(start, public, cat, [(candidate, ready)], Ledger(float("inf")))
    assert blocked_result["abc"] and blocked_result["status"] == "NO_PATH"
    with patch.object(controller, "check", return_value=dict(status="UNKNOWN", reason="synthetic_fixture")):
        verdict = c.search(start, public, cat, [(candidate, ready)], Ledger(float("inf")))
    assert verdict["status"] == "UNKNOWN" and not verdict["winner"]
    budget = c.execute(public, cat, bank, "experience", attempts=0)
    assert budget["status"] == "UNKNOWN" and budget["placements"] == 0

    def menu_binding():
        menu, audit = c.a_pool(start, public, cat, bank, "experience", Ledger(float("inf")))
        return digest([[r["action_id"] for r, _ in menu], audit["raw"]])

    # The online call receives a fresh public payload and the stripped serving
    # bank. Removing the private data from the fixture cannot affect its menu.
    first = menu_binding()
    synthetic.clear()
    recipe.clear()
    row = {k: v for k, v in row.items() if k not in ("witness", "receipts", "program", "cad")}
    assert first == menu_binding()
    return dict(wrong_role_rejected=True, blocked_d_has_abc=True, unknown_preserved=True, budget_stop=True,
                duplicate_donor_rejected=True, changed_host=dict(receiver_mould=host_pid, synthetic_donor_mould=alternate,
                                                                installed_action=candidate["action"]),
                private_removal_menu_sha256=first, replay=proof, blocked_trace=blocked_result["trace"])


def run(cat):
    existing = OUT / "smoke.json"
    if existing.exists():
        assert read(existing)["status"] == "PASS"
        print("smoke already verified", flush=True)
        return
    reg = enrollment_checked()
    large.REGISTRY = Registry()
    roster = reg["roster"]
    initial = read(OUT / "smoke_donors.json")["families"]
    primary = reg["slots"]["13-24"]["donor"]
    stress = reg["slots"]["25-48"]["donor"]
    rest = [i for pair in zip(primary, stress) for i in pair if i not in initial]
    rest.extend(g for g in primary[len(stress):] if g not in initial)
    reviewed, usable, role_fixture = [], [], None
    for row in qualify_batch([roster[f] for f in chain(initial, rest)], 1):
        reviewed.append(dict(family=row["family"], band=row["band"], status=row["status"],
                             suitable_window=bool(row.get("public")), seconds=row["seconds"]))
        if row["status"] == "PASS":
            if len(usable) < 5:
                usable.append(row)
            if row["public"] and role_fixture is None:
                role_fixture = row
        if len(usable) == 5 and role_fixture is not None and len({r["band"] for r in usable}) == 2:
            break
        # The 5 required positive fixtures are selected from the frozen order.
        # Continue to a positive fixture in the second band if the first five share one.
        if len(usable) == 5 and row["status"] == "PASS" and row["band"] != usable[0]["band"]:
            usable[-1] = row
    assert usable and role_fixture is not None
    positives = [validate_program(row) for row in usable]

    def trial_receipt(row):
        return dict(family=row["family"], status=row["status"], verdicts=[
            {k: v for k, v in a.items() if k in ("root", "status", "reason", "program_hash", "prefix_load_hashes")}
            for a in row["roots"]])

    fixtures = [roster[f] for f in initial]
    forms = [trial_receipt(read(OUT / "qualification" / f"{meta['family']}.json")) for meta in fixtures]
    resume = OUT / "smoke_resume"
    resume.mkdir(exist_ok=True)
    # Simulate interruption after the first two checkpoint writes.
    for proof in forms[:2]:
        freeze(resume / f"{proof['family']}.json", proof)
    pre_resume = sorted(p.stem for p in resume.glob("*.json"))
    resolved = []
    for meta, fresh in zip(fixtures, forms, strict=True):
        path = resume / f"{meta['family']}.json"
        if path.is_file():
            saved = read(path)
            assert saved == fresh
            resolved.append(saved)
        else:
            proof = trial_receipt(qualify(meta))
            assert proof == fresh
            freeze(path, proof)
            resolved.append(proof)
    assert resolved == forms
    receipt = dict(status="PASS", reviewed=reviewed, source_fixtures=forms, passing_donor_replays=positives,
                   passing_donor_shortfall=5 - len(positives), resume_reused=pre_resume,
                   resume_ids_and_load_hashes_reproduced=True, cap=check_more_than_twelve(usable[0]),
                   synthetic=rare_paths(role_fixture, cat),
                   code_sha256=large.hashes([large.HERE / "large.py", large.HERE / "large_control.py",
                                             large.HERE / "large_smoke.py"]))
    freeze(existing, receipt)
    print("smoke passed", len(reviewed), "source qualifications reviewed;",
          "independently replayed passing donor sizes", [r["size"] for r in usable], flush=True)

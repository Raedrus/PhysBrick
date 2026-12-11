"""Donor bindings and paired finite-menu search for four public attachment roles."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import bricknet
from bricknet.graph import _part_info
from bricknet.tree import i2id, id2i
import numpy as np

import controller
from checked_io import save
from controlled import CAT, Catalogue, IDENTITY, child_port, digest, geometry_status, occupied_ports, verify_goal
from controller import Ledger, check_step, generate, realize, replay
from decoding import connector_directions
from execute_plan import local_pose
from large import BANDS, HERE, OUT, ROLES, enrollment_checked, freeze, hashes, order, verify_hashes
from opportunity import CueMatcher, port_type
from port_binding import binding_signature, receiving_port
from procedure_model import steps
from week2 import PROFILES, TABLE, fingerprint, read

ARMS = ("stock", "expanded_geometry", "experience")
RAW, ATTEMPTS, SECONDS = 48, 96, 120
CATALOGUE = None
BANK = None


def catalogue():
    return Catalogue(read(TABLE), read(PROFILES))


def cue_spec(meta):
    cues, ambiguous = CueMatcher().parse(meta["caption"])
    return dict(cues=cues, ambiguous_clauses=ambiguous,
                relation_status="ungradable",
                rule="Literal part/colour cues. The rule does not assign spatial clauses to unique part roles.")


def bank_key(public):
    goals = public["goals"]
    return digest([(goals[r]["mould"], goals[r].get("parent"), goals[r].get("joint")) for r in ROLES[:3]])


def parse_action(action):
    host, command = action.splitlines()[1].split(" ", 1)
    return id2i(host), command


def mapped_candidate(state, public, item, origin, rank):
    host, port, command, donor = item
    goal = public["goals"]["A"]
    pid = CAT.name_to_id[goal["mould"]]
    hpid = state.graph.part_ids[host]
    action = f"{i2id(state.depth)} {goal['mould']} | {goal['colour']}\n{i2id(host)} {command}\n"
    try:
        child = child_port(command, pid)
        pose = state.graph.transforms[host] @ local_pose(hpid, pid, command)
    except (IndexError, KeyError, ValueError, TypeError):
        return None
    return dict(action=action, action_id=digest([public["case_id"], state.text, action]),
                pose=pose.tolist(), host=host, host_port=port, child_port=child,
                joint=command.split()[0], rank=rank, origin=origin,
                donor=donor["family"] if donor else None,
                changed_host=bool(donor and donor["host_mould"] != hpid))


def signature(candidate):
    return (candidate["host"], candidate["host_port"], candidate["child_port"],
            tuple(np.rint(np.asarray(candidate["pose"])[:3].ravel() * 1e5).astype(int)))


def check_role(end, public, role, row):
    goal = public["goals"][role]
    host = row["host"]
    assert (host < public["depth"] if role == "A" else
            host == public["depth"] + ROLES.index(goal["parent"]))
    assert role == "A" or row["joint"] == goal["joint"]
    verify_goal(end, row, host, row["joint"], goal)


def replay_goal(public, actions):
    state, receipts = replay(public["prefix"], public["frame"])
    assert state is not None and state.depth == public["depth"]
    ledger = Ledger(float("inf"), depth_limit=48)
    graphs = [state]
    for role, action in zip(ROLES, actions, strict=True):
        host, cmd = parse_action(action)
        hpid = state.graph.part_ids[host]
        row = mapped_candidate(state, {**public, "goals": {"A": public["goals"][role]}},
                               (host, receiving_port(cmd, hpid), cmd, None), "replay", 0)
        assert row["action"] == action
        state, event = check_step(state, action, np.asarray(public["frame"]), ledger)
        assert state is not None, event
        check_role(state, public, role, row)
        receipts.append(event)
        graphs.append(state)
    return graphs, receipts


def donor_recipe(row):
    public = row["public"]
    states, receipts = replay_goal(public, row["witness"])
    interfaces = []
    for i, action in enumerate(row["witness"]):
        host, cmd = parse_action(action)
        parent, child = states[i].graph.part_ids[host], states[i+1].graph.part_ids[-1]
        hport, cport = receiving_port(cmd, parent), child_port(cmd, child)
        interfaces.append(dict(parent_index=host, parent_mould=parent, child_mould=child,
                               parent_port=hport, child_port=cport, command=cmd,
                               joint=cmd.split()[0], parent_type=port_type(parent, hport),
                               child_type=port_type(child, cport),
                               parent_frame=_part_info(parent).frames[hport].tolist(),
                               child_frame=_part_info(child).frames[cport].tolist(),
                               relative_mould_frame=local_pose(parent, child, cmd).tolist()))
    later = interfaces[3]
    assert (later["parent_index"], later["parent_port"]) not in occupied_ports(states[3].graph)
    ingress = interfaces[0]
    recipe = dict(family=row["family"], band=row["band"], public_goal=public["goals"],
                  key=bank_key(public), host_mould=ingress["parent_mould"],
                  host_type=ingress["parent_type"], signature=binding_signature(ingress["command"]),
                  child_port=ingress["child_port"], interfaces=interfaces[:3], later_open_port=later,
                  actions=row["witness"], witness_load_hashes=[r["load"]["input_sha256"] for r in receipts],
                  units={"translation": "LDraw unit", "rotation": "dimensionless matrix"})
    return recipe


def serving_bank(recipes):
    result = defaultdict(list)
    for recipe in recipes:
        result[recipe["key"]].append({k: recipe[k] for k in
                                    ("family", "host_mould", "host_type", "signature", "child_port")})
    return {k: sorted(rows, key=lambda r: order(r["family"])) for k, rows in result.items()}


def donor_stream(state, public, cat, bank):
    offers = bank.get(bank_key(public), ())
    gid = CAT.name_to_id[public["goals"]["A"]["mould"]]
    occupied = occupied_ports(state.graph)
    for host, hpid in enumerate(state.graph.part_ids):
        for hp, commands in cat.by_port(hpid, gid, None).items():
            if (host, hp) in occupied:
                continue
            connector = port_type(hpid, hp)
            for donor in offers:
                if tuple(donor["host_type"]) != connector:
                    continue
                for cmd in commands:
                    if (binding_signature(cmd) == tuple(donor["signature"])
                            and child_port(cmd, gid) == donor["child_port"]):
                        yield host, hp, cmd, donor


def diversified(state, raw):
    # Nested round robin over host site, world-facing connector direction and
    # command rotation. A repeated direction or yaw takes its next turn later.
    sites = {}
    for h, p, cmd in raw:
        pid = state.graph.part_ids[h]
        vector = state.graph.transforms[h][:3, :3] @ connector_directions(pid)[p]
        direction = tuple(np.rint(vector * 100).astype(int))
        fields = cmd.split()
        yaw = tuple(fields[5:])
        sites.setdefault(h, {}).setdefault(direction, {}).setdefault(yaw, deque()).append((h, p, cmd))
    active = deque(deque(deque(commands.values()) for commands in dirs.values()) for dirs in sites.values())
    while active:
        host = active.popleft()
        direction = host.popleft()
        yaw = direction.popleft()
        yield yaw.popleft()
        if yaw:
            direction.append(yaw)
        if direction:
            host.append(direction)
        if host:
            active.append(host)


def rank_row(state, row, goal):
    from controlled import world_vertices
    pid = CAT.name_to_id[goal["mould"]]
    clearance = -float(world_vertices(pid, np.asarray(row["pose"]))[:, 1].max())
    return (-round(clearance, 6), row["host"], row["host_port"], digest(row["action"]))


def a_pool(state, public, cat, bank, arm, ledger, *, raw_limit=RAW):
    used, counts, log = set(), Counter(), []
    child = CAT.name_to_id[public["goals"]["A"]["mould"]]
    geometry = cat.raw(state, child, range(state.depth), None)
    frame = np.asarray(public["frame"])
    missing = False
    donor_rows = bank.get(bank_key(public), ()) if arm == "experience" else ()
    counts["typed_donors"] = len(donor_rows)

    def attempt(item, origin):
        nonlocal missing
        if not ledger.available() or len(log) >= raw_limit:
            return None
        row = mapped_candidate(state, public, item, origin, len(log))
        host, port, cmd, donor = item
        entry = dict(origin=origin, host=host, host_port=port, command=cmd,
                     donor=donor["family"] if donor else None)
        log.append(entry)
        counts[f"raw_{origin}"] += 1
        if row is None:
            entry["result"] = "invalid_command"
            return None
        sig = signature(row)
        if sig in used:
            entry["result"] = "duplicate"
            counts[f"duplicate_{origin}"] += 1
            return None
        used.add(sig)
        ledger.placements += 1
        ledger.geometry_calls += 1
        ready, reason = realize(state, row["action"], frame)
        entry["result"] = reason
        if ready is None:
            missing |= geometry_status(reason) == "UNKNOWN"
            counts[f"rejected_{origin}"] += 1
            return None
        check_role(ready, public, "A", row)
        counts[f"legal_{origin}"] += 1
        return row, ready

    stock = []
    while len(stock) < 6 and len(log) < raw_limit and ledger.available():
        raw = next(geometry, None)
        if raw is None:
            break
        got = attempt((*raw, None), "stock")
        if got:
            stock.append(got)
    extras = []
    lookup_start = monotonic()
    if arm == "experience" and donor_rows:
        mapped = list(islice(donor_stream(state, public, cat, bank), max(0, raw_limit - len(log))))
        mapped.sort(key=lambda item: (item[0], item[1], order(item[3]["family"]), item[2]))
        counts["typed_donors_with_candidate"] = len({d["family"] for _, _, _, d in mapped})
        for offer in mapped:
            got = attempt(offer, "donor")
            if got:
                extras.append(got)
            if len(extras) == 4 or not ledger.available() or len(log) >= raw_limit:
                break
    lookup_seconds = monotonic() - lookup_start if arm == "experience" else 0.
    if arm != "stock" and len(extras) < 4 and len(log) < raw_limit and ledger.available():
        remainder = list(islice(geometry, raw_limit - len(log)))
        for raw in diversified(state, remainder):
            got = attempt((*raw, None), "fallback" if arm == "experience" else "geometry_extra")
            if got:
                extras.append(got)
            if len(extras) == 4 or not ledger.available():
                break
    selected = sorted(stock + extras, key=lambda pair: rank_row(state, pair[0], public["goals"]["A"]))
    assert len(log) <= raw_limit and len(selected) == len({signature(r) for r, _ in selected})
    return selected, dict(raw=log, counts=counts, shared=[r["action_id"] for r, _ in stock],
                          lookup_mapping_seconds=lookup_seconds, unknown_geometry=missing)


def search(state, public, cat, rows, ledger, *, exhaustive=False):
    tested, searches = [], []
    frame = np.asarray(public["frame"])
    unknown = False
    abc = False
    winner = None
    abc_path = None

    def descend(parent, index, path):
        nonlocal unknown, abc, abc_path
        if index == 4:
            return path
        if index == 3:
            abc = True
            if abc_path is None:
                abc_path = list(path)
        if not ledger.available():
            unknown = True
            return None
        role = ROLES[index]
        choices, audit = cat.menu(parent, public, role, cap=4)
        searches.append(dict(role=role, state_hash=audit["state_hash"], raw=audit["raw"],
                             distinct=len(choices)))
        choices.sort(key=lambda row: rank_row(parent, row, public["goals"][role]))
        for row in choices:
            if not ledger.available():
                unknown = True
                break
            end, receipt = check_step(parent, row["action"], frame, ledger)
            tested.append(dict(role=role, candidate=row, receipt=receipt))
            if end is not None:
                check_role(end, public, role, row)
                found = descend(end, index + 1, [*path, row["action"]])
                if found:
                    return found
            else:
                unknown |= receipt.get("load", {}).get("status", geometry_status(receipt["geometry"])) == "UNKNOWN"
        return None

    by_a = []
    for row, prepared in rows:
        if not ledger.available():
            unknown = True
            break
        end, receipt = check_step(state, row["action"], frame, ledger, prepared=prepared)
        tested.append(dict(role="A", candidate=row, receipt=receipt))
        labc, prev_unknown = abc, unknown
        abc, unknown = False, False
        found = None
        if end is not None:
            check_role(end, public, "A", row)
            found = descend(end, 1, [row["action"]])
        else:
            unknown = receipt.get("load", {}).get("status") == "UNKNOWN"
        by_a.append(dict(action_id=row["action_id"], origin=row["origin"], donor=row["donor"],
                         changed_host=row["changed_host"], abc=abc,
                         status="PASS" if found else "UNKNOWN" if unknown else "NO_PATH", actions=found))
        abc, unknown = abc or labc, unknown or prev_unknown
        if found:
            if winner is None:
                winner = dict(actions=found, candidate=row)
            if not exhaustive:
                break
    return dict(status="PASS" if winner else "UNKNOWN" if unknown else "NO_PATH",
                abc=abc, abc_actions=abc_path, winner=winner, candidates=by_a, trace=tested, branch_menus=searches)


def execute(public, cat, bank, arm, *, attempts=ATTEMPTS, raw_limit=RAW):
    state, _ = replay(public["prefix"], public["frame"])
    assert state is not None and state.depth == public["depth"]
    start = monotonic()
    ledger = Ledger(start + SECONDS, placement_limit=attempts, check_limit=attempts, depth_limit=48,
                    geometry_limit=attempts)
    menu, audit = a_pool(state, public, cat, bank, arm, ledger, raw_limit=raw_limit)
    result = search(state, public, cat, menu, ledger)
    duration = monotonic() - start
    if result["status"] != "PASS" and (audit["unknown_geometry"] or not ledger.available()):
        result["status"] = "UNKNOWN"
    if duration > SECONDS:
        result["status"] = "UNKNOWN"
        result["winner"] = None
    if result["winner"]:
        _, receipts = replay_goal(public, result["winner"]["actions"])
        result["winner"]["independent_replay"] = receipts
    assert ledger.placements <= attempts and ledger.checks <= attempts
    return dict(arm=arm, a_menu=[r for r, _ in menu], pool=audit, placements=ledger.placements,
                checks=ledger.checks, seconds=duration, **result)


def offline(public, cat, record):
    state, _ = replay(public["prefix"], public["frame"])
    assert state is not None
    retained = []
    for row in record["a_menu"]:
        end, reason = realize(state, row["action"], np.asarray(public["frame"]))
        assert end is not None, reason
        retained.append((row, end))
    ledger = Ledger(float("inf"), placement_limit=1_000_000, check_limit=1_000_000, depth_limit=48,
                    geometry_limit=1_000_000)
    start = monotonic()
    result = search(state, public, cat, retained, ledger, exhaustive=True)
    for a in result["candidates"]:
        if a["actions"]:
            _, a["independent_replay"] = replay_goal(public, a["actions"])
    assert len(result["candidates"]) == len(retained)
    assert record["status"] != "PASS" or result["status"] == "PASS"
    return result | dict(checks=ledger.checks, placements=ledger.placements, seconds=monotonic() - start)


def counts(public, cat):
    state, _ = replay(public["prefix"], public["frame"])
    pid = CAT.name_to_id[public["goals"]["A"]["mould"]]
    occupied = occupied_ports(state.graph)
    ports = [(h, p) for h, host in enumerate(state.graph.part_ids)
             for p in cat.by_port(host, pid, None) if (h, p) not in occupied]
    return {"compatible_free_ports": len(ports), "available_host_sites": len({h for h, _ in ports})}


def cohort_and_bank():
    started = monotonic()
    reg = enrollment_checked()
    files = {f: OUT / "qualification" / f"{f}.json" for f in reg["roster"]}
    assert all(path.is_file() for path in files.values())
    recipes, public, private, baseline, counts_by_family = [], {}, {}, {}, {}
    cat = catalogue()
    matcher = CueMatcher()
    for band, slots in reg["slots"].items():
        panel = []
        for role, families in slots.items():
            receiver_count = 0
            for f in families:
                row = read(files[f])
                if role == "receiver" and row["status"] == "PASS" and row["caption"] and len(panel) < BANDS[band][6]:
                    panel.append(dict(id=f, family=f, caption=row["caption"], source=row["source"],
                                      reference_size=row["size"], domain=row["domain"], explicit_caption=cue_spec(row)))
                if not row.get("public"):
                    continue
                pub = row["public"]
                if role == "donor":
                    recipes.append(donor_recipe(row))
                else:
                    _, receipt = replay_goal(pub, row["witness"])
                    if receiver_count < BANDS[band][5]:
                        public[f] = pub
                        private[f] = dict(witness=row["witness"], replay=receipt, source_program=row["program"])
                        receiver_count += 1
                counts_by_family[f] = counts(pub, cat)
        baseline[band] = dict(cases=panel, cue_rule=matcher.specification(), band=band,
                              selection="Original caption and complete nominal replay before window filtering")
    artifacts = {"donor_recipes.json": recipes, "donor_index.json": serving_bank(recipes),
                 "controlled_public.json": public, "controlled_private.json": private,
                 "from_empty_panels.json": baseline, "compatible_sites.json": counts_by_family}
    for name, data in artifacts.items():
        freeze(OUT / name, data)
    receipt = OUT / "donor_registration.json"
    frozen = dict(input_sha256=hashes([OUT / "enrollment.json", OUT / "smoke.json", OUT / "smoke_donors.json",
                                      *[OUT / name for name in artifacts], *files.values(), TABLE, PROFILES,
                                      HERE / "large.py", HERE / "large_control.py", HERE / "run.sh",
                                      Path("experiments/briconstrain_20261207/controller.py"),
                                      Path("experiments/framed_experience/world.py"),
                                      Path("data/physical_properties/bricknet_training_cog_v3/checker_profile.json")]),
                  arms=ARMS, caps=dict(raw_a=RAW, placements=ATTEMPTS, checks=ATTEMPTS, seconds=SECONDS,
                                       later_per_state=4), bank_rule="Exact A/B/C moulds and typed B/C role edges. Transfer A only.",
                  cold_library_seconds=read(receipt)["cold_library_seconds"] if receipt.exists() else monotonic()-started)
    freeze(receipt, frozen)
    print("donors", Counter(r["band"] for r in recipes), "controlled", Counter(p["band"] for p in public.values()),
          "baseline", {band: len(panel["cases"]) for band, panel in baseline.items()}, flush=True)


def run_online(public):
    directory = OUT / "controlled_online"
    directory.mkdir(exist_ok=True)
    path = directory / f"{public['family_id']}.json"
    if path.exists():
        row = read(path)
        assert row["case_id"] == public["case_id"]
        return row
    rotation = int(public["case_id"], 16) % len(ARMS)
    results = {}
    for arm in ARMS[rotation:] + ARMS[:rotation]:
        cat = catalogue()
        results[arm] = execute(public, cat, BANK, arm)
    shares = [r["pool"]["shared"] for r in results.values()]
    assert shares[0] == shares[1] == shares[2]
    # A donor reproducing a geometry extra is common coverage, not a novel placement.
    geometry = {signature(row) for row in results["expanded_geometry"]["a_menu"]}
    for row in results["experience"]["a_menu"]:
        row["distinct_from_geometry"] = signature(row) not in geometry
    for candidate in results["experience"]["candidates"]:
        a = next(r for r in results["experience"]["a_menu"] if r["action_id"] == candidate["action_id"])
        candidate["distinct_from_geometry"] = a["distinct_from_geometry"]
    record = dict(family=public["family_id"], band=public["band"], case_id=public["case_id"], arms=results)
    save(path, record)
    return record


def run_offline(public):
    directory = OUT / "controlled_offline"
    directory.mkdir(exist_ok=True)
    path = directory / f"{public['family_id']}.json"
    source = OUT / "controlled_online" / path.name
    if path.exists():
        row = read(path)
        assert row["online_sha256"] == fingerprint(source) and row["case_id"] == public["case_id"]
        return row
    online = read(source)
    geometry = {signature(r) for r in online["arms"]["expanded_geometry"]["a_menu"]}
    results = {}
    for arm, result in online["arms"].items():
        value = offline(public, CATALOGUE, result)
        for a, row in zip(value["candidates"], result["a_menu"], strict=True):
            assert a["action_id"] == row["action_id"]
            a["distinct_from_geometry"] = signature(row) not in geometry
        results[arm] = value
    row = dict(family=public["family_id"], band=public["band"], case_id=public["case_id"],
               online_sha256=fingerprint(source), arms=results)
    save(path, row)
    return row


def batch(fn, cases, workers):
    if workers == 1:
        yield from map(fn, cases)
    else:
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
            yield from executor.map(fn, cases)


def smoke():
    import large_smoke
    large_smoke.run(catalogue())


def run(stage, workers):
    global BANK, CATALOGUE
    assert workers >= 1
    if stage == "smoke":
        smoke()
    elif stage == "donors":
        cohort_and_bank()
    else:
        frozen = read(OUT / "donor_registration.json")
        verify_hashes(frozen["input_sha256"])
        BANK = read(OUT / "donor_index.json")
        CATALOGUE = catalogue()
        cases = list(read(OUT / "controlled_public.json").values())
        for fn, folder in ((run_online, "controlled_online"), (run_offline, "controlled_offline")):
            for i, row in enumerate(batch(fn, cases, workers), 1):
                print(folder, i, len(cases), row["band"], row["family"][:12],
                      {a: r["status"] for a, r in row["arms"].items()}, flush=True)
            freeze(OUT / f"{folder}_lock.json", dict(
                files_sha256=hashes([OUT / folder / f"{p['family_id']}.json" for p in cases])))

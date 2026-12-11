"""Registered multi-step PhysBrick consequence pilot."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import resource
import shlex
import sys
from time import monotonic
from unittest.mock import patch

import bricknet
import numpy as np

from attachments import FAMILY_FILE, REG, exclusions
from checked_io import save
import controller
from controller import Assembly, Ledger, check_step, replay
from controlled import Catalogue, FEATURES, IDENTITY, digest, grade_witness, gravity_features, label_case, public_case
from stage11_enroll import Registry, conflict
from e2brick_plus.thesis_physics import thesis_profile
from week2 import BASE, EXCLUSION, GT, HARVEST, PROFILES, TABLE, fingerprint, read


OUT = Path("outputs/thesis_physics/physbrick_consequence_v1")
SCRIPTS = Path("experiments/physbrick_consequence_v1")
PLAN = Path("docs/progress/2026-12-09-physbrick-consequence-handoff.md")
CUE_PLAN = Path("docs/progress/2026-12-09-physbrick-caption-quality-plan.md")
RESERVE = OUT.parent / "physbrick_startup_width_20261209/stage_reserve"
HISTORICAL = OUT.parent / "product_transfer/repeat_enrollment.json"
OLD_EXPOSURES = OUT.parent / "experience_refit/split.json"
PROFILE_PATH = Path("data/physical_properties/bricknet_training_cog_v3/checker_profile.json")
TRAIN_GATE = {"mixed_families": 30, "geometry_miss_mixed_families": 10}


def pinned_sources():
    paths = [PLAN, CUE_PLAN, EXCLUSION, HISTORICAL, OLD_EXPOSURES, FAMILY_FILE, REG / "derived_graphs.npz",
             PROFILE_PATH, TABLE, PROFILES, HARVEST / "family_split.json",
             HARVEST / "train_gt_rows.jsonl", HARVEST / "val_gt_rows.jsonl",
             RESERVE / "reserve_cohort.json", RESERVE / "reserve_split_audit.json",
             BASE / "decision.json", GT / "gt_corpus_audit.json", RESERVE / "results.json",
             Path("experiments/briconstrain_20261207/controller.py"),
             Path("experiments/briconstrain_20261207/decoding.py"),
             Path("experiments/briconstrain_20261207/joint_coverage.py"),
             Path("experiments/framed_experience/world.py"),
             Path("src/e2brick_plus/thesis_physics.py"),
             Path("src/e2brick_plus/future_mechanics.py")]
    profile = thesis_profile()
    paths.extend(Path(profile[field]) for field in ("mass_registry", "com_registry"))
    return {str(path): fingerprint(path) for path in paths}


def core_hashes():
    return {str(path): fingerprint(path) for path in (SCRIPTS / "run.py", SCRIPTS / "controlled.py")}


def verify_registration(out):
    file = out / "registration.json"
    data = read(file)
    assert data["input_sha256"] == pinned_sources() and data["branch_code_sha256"] == core_hashes(), (
        "Registered inputs or branch code differ. Use a new output version."
    )
    assert all(fingerprint(out / name) == digest for name, digest in data["case_files_sha256"].items())
    return fingerprint(file)


def save_rows(path, rows):
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                               for row in rows))
    pending.replace(path)


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def protected_families():
    approved = read(EXCLUSION)
    old, _ = exclusions()
    history = set(read(OLD_EXPOSURES)["excluded_sink_families"])
    assert len(approved["family_ids"]) == 144 and len(old) == len(history) == 23
    return set(approved["family_ids"]) | old | history, {
        str(EXCLUSION): len(approved["family_ids"]), str(HISTORICAL): len(old), str(OLD_EXPOSURES): len(history),
    }


def inventory(registry, family):
    return Counter(map(int, registry.inventory(family)))


def select_cases(out):
    reg = Registry()
    protected, provenance = protected_families()
    blocked = {family: inventory(reg, family) for family in protected if family in reg.rows}
    assert len(blocked) == len(protected)
    source_split = read(HARVEST / "family_split.json")
    assert not (set(source_split["train"]) & set(source_split["val"]))
    source = {split: {row["family"]: row["prefix"] for row in read_rows(HARVEST / f"{split}_gt_rows.jsonl")
                     if row["kind"] == "gt_eos"} for split in ("train", "val")}
    assert all(set(source[split]) <= set(source_split[split]) for split in source)
    accepted, private, universe, audit, kept = {}, {}, {}, {}, {}
    for split in ("train", "val"):
        accepted[split], private[split], universe[split], kept[split] = [], [], {}, {}
        for family, program in sorted(source[split].items()):
            assert reg.rows[family]["development_split"] == "TRAIN"
            inv = inventory(reg, family)
            reason = None
            if family in protected:
                reason = "protected_family"
            elif any(conflict(inv, other) for other in blocked.values()):
                reason = "protected_inventory_jaccard_ge_0_8"
            elif split == "val" and any(conflict(inv, other) for other in kept["train"].values()):
                reason = "train_inventory_jaccard_ge_0_8"
            if reason:
                universe[split][family] = reason
                continue
            kept[split][family] = inv
            case, witness, reason = public_case(family, program)
            if split == "train" and case:
                state, receipt = replay(program, np.eye(3), mechanics=True)
                if state is None:
                    evidence = receipt[-1].get("load", {})
                    reason = "identity_source_replay/" + evidence.get("reason", receipt[-1]["geometry"])
                    case, witness = None, None
                else:
                    witness["source_replay"] = receipt
            universe[split][family] = reason or ("eligible" if split == "train" else "structurally_eligible_unreplayed")
            if case:
                accepted[split].append(case)
                private[split].append(witness)
        audit[split] = dict(scanned=len(source[split]), counts=Counter(universe[split].values()), by_family=universe[split])
    assert not (set(kept["train"]) & set(kept["val"]))
    assert all(not conflict(a,b) for a in kept["train"].values() for b in kept["val"].values())
    assert len(accepted["train"]) >= 5
    for split in source:
        save_rows(out / f"{split}_public.jsonl", accepted[split])
        save_rows(out / f"{split}_private_source.jsonl", private[split])
    save(out / "eligibility.json", audit)
    save(out / "inclusion.json", dict(sources={split: list(rows) for split, rows in source.items()},
         eligible={split: [x["family_id"] for x in accepted[split]] for split in accepted},
         protected_sources=provenance, protected_family_count=len(protected), protected_pair_conflicts=0,
         train_validation_family_overlap=0, train_validation_inventory_conflicts=0))
    return accepted


def register(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "registration.json").exists():
        return verify_registration(out)
    assert all(not path.is_file() for path in out.iterdir()), "Choose an unused output directory"
    began = monotonic()
    before = pinned_sources()
    cases = select_cases(out)
    files = ["eligibility.json", "inclusion.json"] + [f"{split}_{kind}.jsonl" for split in ("train", "val")
                                                     for kind in ("public", "private_source")]
    libs = {}
    for name in ("numpy", "scipy", "torch", "scikit-learn", "bricknet", "pybullet"):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = "source checkout"
    save(out / "registration.json", dict(
        version="consequence-v1", input_sha256=before, branch_code_sha256=core_hashes(),
        case_files_sha256={name: fingerprint(out / name) for name in files},
        interpreter=sys.executable, python=sys.version, libraries=libs,
        case_rule="ascending SHA-256 family ID, earliest identity-replayed TRAIN ABC window at depth >=2",
        split_rule="historical TRAIN/val IDs, protected ID and multiset Jaccard >=0.8, TRAIN prior to val",
        catalogue_order="round robin host, then public free-port groups from interleaved JointMenus and Expanded commands",
        duplicate_rule="exact command or host/child engagement and world pose rounded to 1e-5",
        geometry_order="passing A, compatible B/C free ports descending, approach clearance descending, original rank",
        tie_rules="original menu index; family ID for enrolment and fold order; hashed connected subset expansion for census",
        limits=dict(a=6,b=4,c=4,raw_per_state=48,offline_distinct=126,online_distinct=24,online_mechanics=24,online_seconds=120),
        goals="supplied mould/colour for A/B/C and linked parent role and connector family for B/C",
        public_fields=list(cases["train"][0]), feature_allowlist=FEATURES, physics_profile=thesis_profile(),
        upstream=dict(controlled="Stage 2.1 harvest, nominal identity replay, catalogue fit may include TRAIN/val",
                      natural="archived Stage 2.3c mixed 6:6 step 150 reserve, existing reference exposure",
                      independent_confirmation=False, stage21_base=read(BASE / "decision.json")["m_ref"]),
        dry_cases=[c["family_id"] for c in cases["train"][:5]], gates=TRAIN_GATE,
        outputs=[*files, "public_cases.jsonl", "menus.jsonl", "branch_receipts.jsonl", "labels.jsonl",
                 "counts.json", "verification.json", "REPORT.md"],
        setup_seconds=monotonic() - began,
    ))
    return verify_registration(out)


def library():
    return Catalogue(read(TABLE), read(PROFILES))


def process_case(out, public, private, catalogue, registration, split):
    folder = out / "by_family" / split
    file = folder / (public["family_id"] + ".json")
    identity = dict(registration=registration, split=split, public_hash=digest(public), private_hash=digest(private))
    if file.exists():
        done = read(file)
        assert done["identity"] == identity and done["public"] == public
        return done
    row = label_case(public, catalogue)
    proof = grade_witness(public, private["actions"])
    row.update(identity=identity, source_witness=proof)
    save(file, row)
    return row


def fixture_checks(cases, dry, private, catalogue):
    verdicts = {"PASS": False, "geometry_rejection": False, "mechanics_FAIL": False, "UNKNOWN": False,
                "empty": False, "duplicate_pose": False, "interrupted": False, "frame_invariance": False}
    first = cases[0]
    state, _ = replay(first["prefix"], np.eye(3))
    action = private[first["case_id"]]["actions"][0]
    child, ok = check_step(state, action, np.eye(3), Ledger(float("inf")))
    verdicts["PASS"] = bool(child) and ok["load"]["status"] == "PASS"
    _, reject = check_step(state, "invalid native action\n", np.eye(3), Ledger(float("inf")))
    verdicts["geometry_rejection"] = reject["geometry"] != "PASS" and "load" not in reject
    for status, test in (("FAIL", "mechanics_FAIL"), ("UNKNOWN", "UNKNOWN")):
        with patch.object(controller, "check", return_value={"status": status, "reason": "dry_test_fixture"}):
            shadow, receipt = check_step(state, action, np.eye(3), Ledger(float("inf")))
        verdicts[test] = shadow is None and receipt["load"]["status"] == status
    with patch.object(catalogue, "raw", return_value=iter(())):
        verdicts["empty"] = not catalogue.menu(state, first, "A")[0]
    a = catalogue.menu(state, first, "A")[0]
    if not a:
        for first in cases[1:]:
            state, _ = replay(first["prefix"], np.eye(3))
            a = catalogue.menu(state, first, "A")[0]
            if a:
                break
    assert a
    candidate = a[0]
    item = (candidate["host"], candidate["host_port"], candidate["action"].splitlines()[1].split(" ", 1)[1])
    with patch.object(catalogue, "raw", return_value=iter((item, item))):
        menu, audit = catalogue.menu(state, first, "A")
    verdicts["duplicate_pose"] = len(menu) == 1 and audit["raw"][-1]["disposition"] == "duplicate_pose_or_command"
    interrupted = label_case(first, catalogue, attempts_limit=0)
    verdicts["interrupted"] = bool(interrupted["receipts"]) and all(
        row["verdict"] == "UNKNOWN" for row in interrupted["receipts"])
    p, axis, hull = np.array([1., 2., 3.]), np.array([0., 1., 0.]), np.array([[1., 2., 3.], [3., 5., 6.]])
    r = np.array([[1.,0.,0.], [0.,0.,-1.], [0.,1.,0.]])
    normal = gravity_features(p, axis, hull)
    verdicts["frame_invariance"] = (np.allclose(normal, gravity_features(r@p,r@axis,hull@r.T,r@axis))
                                    and not np.allclose(normal, gravity_features(r@p,r@axis,hull@r.T)))
    from controlled import reduce_branch
    assert reduce_branch(False, True) == "UNRESOLVED" and reduce_branch(False, False) == "NO_SUCCESS_IN_MENU"
    assert reduce_branch(True, True) == "SUCCESS"
    shadow_future = {key: dict(value, actions=list(reversed(value["actions"]))) for key, value in private.items()}
    assert any(row["actions"] != private[key]["actions"] for key, row in shadow_future.items())
    # The public grader receives only public states; a fresh invocation has no access to either private mapping.
    before = digest([(row["menus"],row["labels"]) for row in dry])
    rerun = [label_case(case, catalogue) for case in cases]
    after = digest([(row["menus"],row["labels"]) for row in rerun])
    verdicts["private_data_removal_and_shuffle"] = before == after
    assert all(verdicts.values()), verdicts
    return verdicts


def preflight(out):
    registration = register(out)
    cases = read_rows(out / "train_public.jsonl")[:5]
    private = {r["case_id"]: r for r in read_rows(out / "train_private_source.jsonl")[:5]}
    catalogue = library()
    dry = [process_case(out, case, private[case["case_id"]], catalogue, registration, "train") for case in cases]
    existing = [fingerprint(out / "by_family/train" / f"{c['family_id']}.json") for c in cases]
    resumed = [process_case(out, case, private[case["case_id"]], catalogue, registration, "train") for case in cases]
    assert dry == resumed
    assert existing == [fingerprint(out / "by_family/train" / f"{c['family_id']}.json") for c in cases]
    checks = fixture_checks(cases, dry, private, catalogue)
    save(out / "preflight.json", dict(registration=registration, completed=5, checks=checks, exact_resume=5,
         source_positive_control=5, cases=[dict(family=row["public"]["family_id"], **row["cost"]) for row in dry]))
    print("P0 dry run", [{k: row["cost"][k] for k in ("placements","checks","elapsed_s")} for row in dry], flush=True)


def collection(out, split, *, workers=1):
    registration = verify_registration(out)
    cases = read_rows(out / f"{split}_public.jsonl")
    private = {r["case_id"]: r for r in read_rows(out / f"{split}_private_source.jsonl")}
    if split == "val":
        raise ValueError("Validation labeling is invoked only by the frozen matched evaluator")
    cat = library()
    if workers == 1:
        rows = [process_case(out, p, private[p["case_id"]], cat, registration, split) for p in cases]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        tasks = [(p, private[p["case_id"]]) for p in cases]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(partial(worker_case, out, registration, split, cat), tasks, chunksize=5))
    return rows


def worker_case(out, registered, split, catalogue, pair):
    return process_case(out, *pair, catalogue, registered, split)


def family_counts(row):
    labels = row["labels"]
    case = row["public"]
    passing = [r for r in labels if r["immediate"]=="PASS"]
    positive = [r for r in passing if r["label"]=="SUCCESS"]
    negative = [r for r in passing if r["label"]=="NO_SUCCESS_IN_MENU"]
    geometry = min(passing, key=lambda r: r["features"]["geometry_order"], default=None)
    original = next(iter(passing), None)
    menu = row["menus"][0]["candidates"]
    witness_actions = row["source_witness"]["actions"]
    witness_parent = None
    omission = None
    for role, action in zip(("A","B","C"), witness_actions, strict=True):
        options = next((m["candidates"] for m in row["menus"] if m["role"]==role and m["parent_id"]==witness_parent), [])
        found = next((a for a in options if a["action"]==action), None)
        if not found:
            omission = role
            break
        witness_parent = found["action_id"]
    source_a_host = witness_actions[0].splitlines()[1].split()[0]
    from bricknet.tree import id2i
    host_parts = bricknet.parse_sample(case["prefix"]).tree.parts
    source_mould = host_parts[id2i(source_a_host)].part_id
    hosts = {a["action_id"]: a["host"] for a in menu}
    changed = any(host_parts[hosts[r["action_id"]]].part_id != source_mould for r in positive)
    return dict(family_id=case["family_id"], case_id=case["case_id"], enrolled=True,
                candidate_A=len(menu), positive=len(positive), negative=len(negative),
                unresolved=sum(r["label"]=="UNRESOLVED" for r in passing), immediately_passing=len(passing),
                covered=bool(positive), mixed=bool(positive and negative), contrasting_pairs=len(positive)*len(negative),
                geometry_first_success=bool(geometry and geometry["label"]=="SUCCESS"),
                original_first_success=bool(original and original["label"]=="SUCCESS"),
                raw_rank1_success=bool(labels and labels[0]["label"]=="SUCCESS"),
                geometry_miss=bool(positive and geometry and geometry["label"]=="NO_SUCCESS_IN_MENU"),
                original_miss=bool(positive and original and original["label"]=="NO_SUCCESS_IN_MENU"),
                changed_host_mould_success=changed,
                non_wheel=not any(any(token in g["mould"] for token in ("wheel","tyre","tire","rim")) for g in case["goals"].values()),
                source_witness_omission=omission or "none", truncated_menus=sum(m["truncated"] for m in row["menus"]),
                verdicts=Counter(f"{r['role']}/{r['verdict']}/{r['event'].get('load',{}).get('reason',r['event']['geometry'])}"
                                 for r in row["receipts"]), **row["cost"])


def rollup(out, rows):
    counts = [family_counts(row) for row in rows]
    keys = ("enrolled","covered","mixed","geometry_first_success","original_first_success","raw_rank1_success",
            "changed_host_mould_success","non_wheel","geometry_miss","original_miss")
    total = {key: sum(c[key] for c in counts) for key in keys}
    total.update(immediately_feasible_families=sum(c["immediately_passing"]>0 for c in counts),
                 mixed_non_wheel=sum(c["mixed"] and c["non_wheel"] for c in counts),
                 geometry_miss_mixed_families=sum(c["mixed"] and c["geometry_miss"] for c in counts),
                 original_miss_mixed_families=sum(c["mixed"] and c["original_miss"] for c in counts),
                 costs={k: sum(c[k] for c in counts) for k in ("placements","geometry","checks","prefix_replay",
                                                            "validation_replays","raw","duplicates","elapsed_s")},
                 branch_rows={k: sum(c[k] for c in counts) for k in ("candidate_A","positive","negative","unresolved",
                                                                    "immediately_passing","contrasting_pairs","truncated_menus")},
                 source_witness_omission=Counter(c["source_witness_omission"] for c in counts))
    gates = {"mixed_families":total["mixed"]>=TRAIN_GATE["mixed_families"],
             "geometry_miss_mixed_families":total["geometry_miss_mixed_families"]>=TRAIN_GATE["geometry_miss_mixed_families"]}
    save(out / "counts.json", dict(train=total, train_families=counts, eligibility=read(out/"eligibility.json"),
                                   gates=gates, thresholds=TRAIN_GATE, complete=True))
    return counts, gates


def label(out, workers):
    assert (out / "preflight.json").exists() and (out / "audit.json").exists()
    rows = collection(out, "train", workers=workers)
    save_rows(out / "public_cases.jsonl", (r["public"] for r in rows))
    for field, name in (("menus","menus"), ("receipts","branch_receipts"), ("labels","labels")):
        save_rows(out / (name + ".jsonl"), (data for row in rows for data in row[field]))
    save_rows(out / "replay_receipts.jsonl", (dict(case_id=r["public"]["case_id"], prefix_replay=r["prefix_replay"],
                        source_witness=r["source_witness"], successes=r["proofs"]) for r in rows))
    counts, gates = rollup(out, rows)
    for kind, check in (
        ("success",lambda x: x["covered"]),("mixed",lambda x:x["mixed"]),
        ("unresolved_or_empty",lambda x:x["unresolved"] or not x["candidate_A"]),
    ):
        sample = next((i for i,c in enumerate(counts) if check(c)), None)
        if sample is not None:
            save(out / f"example_{kind}.json", rows[sample])
    print("P3 TRAIN gate", gates, "families", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("stage",choices=["preflight","audit","label","fit","evaluate","report"])
    args = p.parse_args()
    began = monotonic()
    if args.stage=="preflight":
        preflight(args.out)
    elif args.stage=="audit":
        from opportunity import audit
        audit(args.out)
    elif args.stage=="label":
        label(args.out,args.workers)
    elif args.stage in {"fit","evaluate"}:
        from learning import fit, evaluate
        (fit if args.stage=="fit" else evaluate)(args.out)
    else:
        from reporting import report
        report(args.out)
    command = 'E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2" bash experiments/briconstrain_20261207/run.sh '
    receipt = dict(phase=args.stage, command=command+shlex.join(sys.argv), seconds=monotonic()-began,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                   utc=datetime.now(timezone.utc).isoformat())
    with (args.out / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(receipt)+"\n")
    if args.stage=="report":
        from reporting import add_commands
        add_commands(args.out)


if __name__=="__main__":
    main()

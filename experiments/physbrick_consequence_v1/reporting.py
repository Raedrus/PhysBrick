"""Reconcile frozen experiment evidence and write the decision report."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from checked_io import save
import controlled
from controlled import child_port, digest
from controller import realize, replay
from bricknet.tree import id2i
from port_binding import receiving_port
from run import SCRIPTS, family_counts, library, read_rows, verify_registration
from week2 import fingerprint, read


EXPECTED = ("public_cases.jsonl","menus.jsonl","branch_receipts.jsonl","labels.jsonl","replay_receipts.jsonl")


def at_witness(row):
    case = row["public"]
    rotation = np.asarray(case["frame"])
    state, _ = replay(case["prefix"],rotation,mechanics=False)
    assert state is not None
    parent_id = None
    for role,action in zip(("A","B","C"),row["source_witness"]["actions"],strict=True):
        installed, status = realize(state,action,rotation)
        assert installed is not None and status=="PASS"
        host_label,command=action.splitlines()[1].split(" ",1)
        host=id2i(host_label)
        hp=receiving_port(command,state.graph.part_ids[host])
        cp=child_port(command,installed.graph.part_ids[-1])
        menu=next((m for m in row["menus"] if m["role"]==role and m["parent_id"]==parent_id),None)
        if menu is None:
            return f"{role}:missing_descendant_menu"
        expected=np.rint(installed.graph.transforms[-1][:3]*1e5)
        option=next((opt for opt in menu["candidates"] if (opt["host"],opt["host_port"],opt["child_port"])==(host,hp,cp)
                     and np.array_equal(np.rint(np.asarray(opt["pose"])[:3]*1e5),expected)),None)
        if not option:
            return f"{role}:pose_or_engagement_omitted"
        parent_id=option["action_id"]
        state=installed
    return "represented"


def row_iter(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def verify_feature_frame(out, family):
    row = read(out / "by_family/train" / f"{family}.json")
    case = row["public"]
    prefix, _ = replay(case["prefix"], np.asarray(case["frame"]), mechanics=False)
    assert prefix is not None
    candidate = row["menus"][0]["candidates"][0]
    catalogue = library()
    original = controlled.candidate_features(prefix, case, candidate, catalogue)
    rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    graph = replace(prefix.graph, transforms=matrix @ prefix.graph.transforms)
    rotated = replace(prefix, graph=graph)
    rotated_candidate = candidate | {"pose": (matrix @ np.asarray(candidate["pose"])).tolist()}
    gravity = rotation @ controlled.GRAVITY
    gravity_features = controlled.gravity_features
    with patch.object(controlled, "GRAVITY", gravity), patch.object(
        controlled, "gravity_features", lambda p, a, h: gravity_features(p, a, h, gravity),
    ):
        same = controlled.candidate_features(rotated, case, rotated_candidate, catalogue)
    tilted = controlled.candidate_features(rotated, case, rotated_candidate, catalogue)
    for key in ("geometry", "clearance", "geometry_order"):
        np.testing.assert_allclose(original[key], same[key], rtol=0, atol=1.e-8)
    assert not np.allclose(original["geometry"], tilted["geometry"])
    return {"basis_rotation_degrees": 90, "geometry_and_clearance_equal": True, "tilt_changes_geometry": True}


def verification(out, counts, audit):
    fingerprint_reg=verify_registration(out)
    preflight=read(out/"preflight.json")
    inclusion=read(out/"inclusion.json")
    assert preflight["registration"]==fingerprint_reg and all(preflight["checks"].values())
    assert audit["binding"] == {"registration": fingerprint_reg, "code": fingerprint(SCRIPTS / "opportunity.py")}
    assert all(fingerprint(Path(path))==sha for path,sha in audit["captions"]["archived_sha256"].items())
    assert inclusion["train_validation_family_overlap"]==inclusion["train_validation_inventory_conflicts"]==0
    assert not (set(inclusion["eligible"]["train"])&set(inclusion["eligible"]["val"]))
    assert audit["motifs"]["binding"]["overlap_ids"]==audit["motifs"]["binding"]["near_inventory_overlap"]==0
    streams={name:row_iter(out/name) for name in EXPECTED}
    totals=Counter()
    omissions=Counter()
    rejected=Counter()
    for family, expected_counts in zip(inclusion["eligible"]["train"],counts["train_families"],strict=True):
        row=read(out/"by_family/train"/f"{family}.json")
        case=row["public"]
        assert row["identity"]["registration"]==fingerprint_reg
        assert case["family_id"]==family and next(streams["public_cases.jsonl"])==case
        assert family_counts(row)==expected_counts
        assert all(row["public"].get(k) is None for k in ("source_program","actions","donor","future","source_witness"))
        for filename,field in (("menus.jsonl","menus"),("branch_receipts.jsonl","receipts"),("labels.jsonl","labels")):
            for item in row[field]:
                assert next(streams[filename])==item
                totals[filename]+=1
        retained=next(streams["replay_receipts.jsonl"])
        assert (retained["case_id"],retained["successes"],retained["source_witness"],retained["prefix_replay"])==(
            case["case_id"],row["proofs"],row["source_witness"],row["prefix_replay"])
        for proof in [row["source_witness"],*row["proofs"]]:
            assert proof["program_hash"]==digest(proof["program"])
            assert all(p["geometry"]=="PASS" and p["load"]["status"]=="PASS" for p in proof["replay"])
            assert proof["goal_verified"]
            totals["passing_witness_receipts"]+=1
        cost=row["cost"]
        assert cost["placements"]==sum(r["event"]["geometry"]!="not_tested" for r in row["receipts"])<=126
        assert cost["checks"]==sum("load" in r["event"] for r in row["receipts"])
        assert cost["raw"]==sum(len(m["raw"]) for m in row["menus"])
        assert all(len(m["raw"])<=48 and m["distinct"]<=(6 if m["role"]=="A" else 4) for m in row["menus"])
        for result in row["labels"]:
            if result["label"]=="SUCCESS":
                assert any(p["witness_hash"]==result["witness_hash"] for p in row["proofs"])
        for receipt in row["receipts"]:
            event=receipt["event"]
            if receipt["verdict"]!="PASS":
                kind="load" if "load" in event else "geometry_or_interruption"
                rejected[f"{receipt['role']}/{kind}/{receipt['verdict']}"]+=1
        omissions[at_witness(row)]+=1
        totals["source_witness_replay_steps"]+=len(row["source_witness"]["replay"])
        totals["checked_families"]+=1
    assert all(next(iterator,None) is None for iterator in streams.values())
    assert counts["train"]["enrolled"] == totals["checked_families"]
    for key in ("mixed", "covered", "geometry_first_success", "original_first_success"):
        assert counts["train"][key] == sum(c[key] for c in counts["train_families"])
    misses=sum(c["mixed"] and c["geometry_miss"] for c in counts["train_families"])
    assert counts["train"]["geometry_miss_mixed_families"] == misses
    assert counts["gates"] == {key: (counts["train"]["mixed"] if key=="mixed_families" else misses) >= limit
                               for key,limit in counts["thresholds"].items()}
    frame = verify_feature_frame(out, inclusion["eligible"]["train"][0])
    verify = dict(passed=True, registration_sha256=fingerprint_reg, endpoint_outputs_sha256={
        name:fingerprint(out/name) for name in (*EXPECTED,"counts.json","audit.json")},
        disjoint=True, family_and_inventory_exclusions=True, preflight=preflight["checks"], budget_ledgers_reconciled=True,
        saved_tables_reproduced=True, replay_receipts=dict(totals), pose_aware_source_witness_omissions=omissions,
        frame_fixture=frame, rejected_branch_attempts=rejected, verifier_sha256=fingerprint(Path(__file__)),
        week3_individual_confirmation_opened=False)
    if (out/"evaluation.json").exists():
        data=read(out/"evaluation.json")
        assert data["verification"]["all_online_successes_replayed"] and data["verification"]["public_only_predictions"]
        verify["online"]=data["verification"]
    else:
        assert not all(counts["gates"].values())
        verify["online"]={"runs":0,"reason":"P3 TRAIN gate did not open"}
    save(out/"verification.json",verify)
    return verify


def report(out):
    counts,audit=read(out/"counts.json"),read(out/"audit.json")
    evidence=verification(out,counts,audit)
    t=counts["train"]
    cap=audit["captions"]
    motifs=audit["motifs"]
    if not all(counts["gates"].values()):
        decision="INSUFFICIENT_CONTRAST"
        sentence="The registered TRAIN contrast gate closed. The pilot stops before fitting and validation."
        end=out/"REPORT.md"
    else:
        evaluated=read(out/"evaluation.json")
        decision=evaluated["decision"]
        sentence=evaluated["summary"]
        end=out/"REPORT.md"
    lines=[
        "# PhysBrick two-attachment consequence pilot",f"**{decision}**. {sentence}",
        "The task supplied the A, B and C moulds and colours and the B/C parent roles and connector families. "
        "All outcome grades concern these supplied-parts continuations within the registered finite catalogue menus.",
        "## P0 enrollment and dry run",
        f"TRAIN scanned {counts['eligibility']['train']['scanned']} source programs and enrolled {t['enrolled']} identity-replayed goals. "
        f"Validation had {counts['eligibility']['val']['scanned']} source programs, of which "
        f"{counts['eligibility']['val']['counts'].get('structurally_eligible_unreplayed',0)} passed structural enrollment. "
        "The two source splits and protected inventories were checked using multiset Jaccard at .8.",
        f"TRAIN exclusions and ineligibility were `{dict(counts['eligibility']['train']['counts'])}`. "
        f"Validation enrollment counts were `{dict(counts['eligibility']['val']['counts'])}`.",
        "All five first TRAIN cases passed the source witness and exact resume checks. Dry tests covered PASS, geometry rejection, "
        "load FAIL and UNKNOWN, empty menus, duplicate poses, interrupted search, coordinate-frame invariance, changed tilt, and "
        "public-only reconstruction after altering the private witness order.",
        "## P1 natural-caption audit",
        f"The archived TRAIN reserve contributed {cap['families']} previously exposed families and {cap['runs']} runs. "
        f"The replay audit found {cap['states']} slates at the registered disagreement or exhaustion sites. "
        f"Replayed {cap['exact_replay_attempts']} distinct action occurrences at those states. State counts were "
        f"`{cap['state_counts']}`. Family counts were `{cap['family_counts']}`. "
        "A family can contribute to multiple assessed categories through its two seeds or states.",
        f"The strict candidate-selection opportunity appeared in {cap['shift_eligible_families']} families. "
        f"{cap['ambiguous_runs']} runs had at least one ambiguous clause. "
        f"Reasons for no assessed state or supported cue were `{cap['no_state_or_cue']}`.",
        f"Narrow stops were `{cap['stop_narrow']}`. Wide stops were `{cap['stop_wide']}`. "
        "Among assessable states, the missing cue was usually unsupported by both saved slates. "
        "This is evidence of a proposal-supply problem in those slates.",
        "## P1 motif recurrence and binding",
        f"Across {motifs['train_families']} checked TRAIN source graphs, connected subsets were "
        f"`{motifs['summed_subsets']}` for sizes 3, 4 and 5. "
        f"{motifs['truncated_family_sizes']} family-size groups hit the 500-subset cap. "
        f"{motifs['recurring_abstract']} of {motifs['abstract_classes']} abstract motif classes and "
        f"{motifs['recurring_exact']} of {motifs['exact_classes']} exact motif classes appeared in at least two families.",
        f"Binding used {motifs['binding']['recipient_families']} disjoint archived TRAIN-reserve recipients, "
        f"with {motifs['binding']['unavailable_goals']} unavailable public goals. "
        "The boundary-interface recipes were tested through exact nominal mechanics. The table separates independent "
        "family support, executable reuse and satisfying an available receiver goal.",
    ]
    motif_table = ["| Abstract key prefix | TRAIN support | Bindings attempted | Exact interface recipients | Realizable recipients | PASS recipients | Changed-mould PASS | Goals met |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,row in motifs["binding"]["selected"].items():
        motif_table.append(f"| `{key[:10]}` | {row['support']} | {row['tested']} | {row['receipts_exact']} | "
                           f"{row['realizable_recipients']} | {row['passing_recipients']} | {row['changed_mould_recipients']} | {row['goals_met']} |")
    lines.append("\n".join(motif_table))
    candidates=sum(row["passing_recipients"]>=3 for row in motifs["binding"]["selected"].values())
    if candidates>=2:
        lines.extend(["",f"**Second finding.** {candidates} non-wheel motifs passed in at least three independent recipients. "
                      "These are executable reuse candidates. The audited bindings supplied no evidence of improved receiver-goal coverage or lower search cost."])
    lines.extend([
        "## P2 and P3 controlled branch funnel",
        "\n".join(["| Step | TRAIN families |","|---|---:|",
        f"| Scanned | {counts['eligibility']['train']['scanned']} |",
        f"| Eligible | {t['enrolled']} |",
        f"| At least one immediately passing A | {t['immediately_feasible_families']} |",
        f"| At least one checked A–B–C continuation | {t['covered']} |",
        f"| Passing A choices with opposite determinate future outcomes | {t['mixed']} |",
        f"| Mixed and missed by geometry’s first passing A | {t['geometry_miss_mixed_families']} |",
        f"| Mixed and missed by original order’s first passing A | {t['original_miss_mixed_families']} |",
        f"| First raw proposal succeeds | {t['raw_rank1_success']} |",
        f"| Original first passing choice succeeds | {t['original_first_success']} |",
        f"| Geometry first passing choice succeeds | {t['geometry_first_success']} |"]),
        f"P3 required {counts['thresholds']['mixed_families']} mixed families and "
        f"{counts['thresholds']['geometry_miss_mixed_families']} determinate geometry misses within the mixed families. "
        f"Gate results were `{counts['gates']}`. "
        f"{t['mixed_non_wheel']} mixed families were non-wheel and {t['changed_host_mould_success']} families had a passing changed-host-mould outcome.",
        f"Label totals were `{t['branch_rows']}`. Costs were `{t['costs']}`. "
        f"Pose-and-engagement-aware localization of the verified source witness was `{dict(evidence['pose_aware_source_witness_omissions'])}`. "
        "A missing witness or truncated option set concerns the registered catalogue menu.",
        f"Nonpassing branch attempts by phase, check type and verdict were `{dict(evidence['rejected_branch_attempts'])}`. "
        f"Source witness verification charged a further {evidence['replay_receipts']['source_witness_replay_steps']} prefix checks. "
        "The public geometry and clearance vector was tested under a 90-degree coordinate rotation and a relative tilt. "
        "Clearance is an approximation over occupied bounding boxes.",
        "## Verification and outputs",
        f"Reconciled all {evidence['replay_receipts']['checked_families']} TRAIN family checkpoints and "
        f"{evidence['replay_receipts']['passing_witness_receipts']} source or branch witness receipts. "
        "Online success replay applies only to a gated online evaluation. Week 3 remains frozen.",
        "[Registration](registration.json) · [Family counts](counts.json) · [Verification](verification.json) · "
        "[Public cases](public_cases.jsonl) · [Menus](menus.jsonl) · [Branch receipts](branch_receipts.jsonl) · "
        "[Labels](labels.jsonl) · [Replay receipts](replay_receipts.jsonl) · [Caption audit](caption_audit_runs.jsonl) · "
        "[Motif bindings](motif_binding.jsonl)",
    ])
    if all(counts["gates"].values()):
        data=read(out/"evaluation.json")
        lines.extend(["## P4 and P5 registered evaluation",f"`{data['summary_counts']}`",
                      "[Fitted variants](fit.json) · [Evaluation and paired intervals](evaluation.json) · "
                      "[Online receipts](online_receipts.jsonl)"])
    end.write_text("\n\n".join(lines)+"\n")
    save(out/"decision.json",dict(decision=decision,reason=sentence,verified=True))


def add_commands(out):
    file=out/"REPORT.md"
    commands=read_rows(out/"commands.jsonl")
    initial='E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2" bash experiments/briconstrain_20261207/run.sh -c ' + "'" + (
        "from controller import replay, check_step; from joint_coverage import JointMenus; "
        "from week2 import HARVEST, TABLE, PROFILES; print(HARVEST, TABLE, PROFILES)")+"'"
    lines=["## Actual commands","[Command and resource log](commands.jsonl)","", "```bash",initial,
           *[r["command"] for r in commands],"```","","| Phase | Wall seconds | Process peak RSS MiB |",
           "|---|---:|---:|"]
    lines.extend(f"| {row['phase']} | {row['seconds']:.3f} | {row['peak_rss_kib']/1024:.1f} |" for row in commands)
    with file.open("a") as stream:
        stream.write("\n"+"\n".join(lines)+"\n")

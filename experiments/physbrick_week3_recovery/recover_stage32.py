"""Complete the authorized Stage 3.2 analysis from saved confirmation artifacts."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def guard_sealed_cohort(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        if Path(os.fsdecode(args[0])).name == "confirmation_cohort_SEALED.json":
            raise PermissionError("Stage 3.2 recovery uses the archived cohort copies")


sys.addaudithook(guard_sealed_cohort)

import numpy as np

from stage31_primary import DECK as PRIMARY_DECK
from stage32_baselines import INFERENCE, INFERENCE_DECK, NATIVE, NATIVE_DECK
from week3_common import (
    BASE_REF, BASELINES, COLLISION, FIXED, LIMITS, MANIFEST, MIXED, NARROW, OUT,
    PRIMARY, PROFILES, SCORER_MODELS, SEEDS, TABLE, WIDE, WINNER,
    collect_block, differences, fingerprint, pinned_policies, read,
    require_preflight_receipt, save, verify_scored_regime, write_results,
)


PLAN = Path("docs/progress/2026-12-09-physbrick-confirmation-protocol.md")
ADDENDUM = "## 4. Post-unseal parity recovery (proposed)"
BLOCKS = ((PRIMARY, PRIMARY_DECK, 752), (NATIVE, NATIVE_DECK, 1128), (INFERENCE, INFERENCE_DECK, 940))
INPUT_RECEIPT = "parity_recovery_inputs.json"
PARITY_RECEIPT = "parity_recovery.json"
DELIVERABLES = (INPUT_RECEIPT, PARITY_RECEIPT, "REPORT.md", "results.json")


def require_paused_state():
    for path in (OUT / "stage33_secondary", OUT / "stage34_finalize", OUT / "verification.json", OUT / "REPORT.md",
                 *(BASELINES / name for name in DELIVERABLES)):
        if path.exists():
            raise FileExistsError(f"Recovery expects an unpublished Stage 3.2 result: {path}")


def input_manifest():
    paths = {
        OUT / "stage30_preflight.json", OUT / "unseal_receipt.json", OUT / "sequence.log",
        OUT / "stage31_primary.log", OUT / "stage32_baselines.log",
        BASELINES / "stage_registration.json", BASELINES / "PARITY_DIAGNOSIS.md",
    }
    for folder, _, _ in BLOCKS:
        paths.update(path for path in folder.rglob("*") if path.is_file())
    assert all(path.resolve().is_relative_to(OUT.resolve()) for path in paths)
    return {str(path): fingerprint(path) for path in sorted(paths)}


def verify_registrations():
    preflight_hash = require_preflight_receipt()
    unseal_path = OUT / "unseal_receipt.json"
    unseal = read(unseal_path)
    assert unseal["preflight_sha256"] == preflight_hash and unseal["family_count"] == 94
    assert unseal["overlaps"] == dict(dev=0, attachment_train=0, harvest_train=0, reserve_train=0, retrieval_train=0)
    recorded = dict(cohort_role="sealed_confirmation_94", preflight_sha256=preflight_hash,
                    unseal_receipt_sha256=fingerprint(unseal_path), options={})
    result = PRIMARY / "results.json"
    primary_hash = fingerprint(result)
    assert read(PRIMARY / "stage_registration.json") == recorded | {"prerequisites": {}}
    assert read(BASELINES / "stage_registration.json") == recorded | {"prerequisites": {str(result): primary_hash}}
    assert "assert key not in result" in (OUT / "stage32_baselines.log").read_text()
    assert "Sequence exit code 1 after stage32_baselines" in (OUT / "sequence.log").read_text()
    return recorded | {"source_cohort_sha256": unseal["cohort_sha256"], "primary_results_sha256": primary_hash}


def verify_visual_cache(root, specs, cohort):
    visual = root / "visual"
    inputs = read(visual / "inputs.json")
    raw = {row["endpoint"]: row for row in inputs["rows"]}
    scored = read(visual / "endpoints.json")
    assert len(raw) == len(inputs["rows"]) == len(scored) == len(specs) * len(cohort["cases"]) * len(SEEDS)
    assert raw.keys() == {row["endpoint"] for row in scored}
    references = inputs["references"]
    assert references.keys() == {case["family"] for case in cohort["cases"]}
    assert all(references[case["family"]]["source"] == case["source"] for case in cohort["cases"])
    expected_score_keys = {row["family"] + "/" + row["image"] for row in scored if row["image"]}
    images = {r["image"] for r in references.values() if r["image"]}
    score_tables = {}
    for metric, model in SCORER_MODELS.items():
        cached = read(visual / f"{metric}.json")
        assert cached["model"] == model and cached["sides"] == ["front", "back"]
        assert cached["scores"].keys() == expected_score_keys
        score_tables[metric] = cached["scores"]
    for row in scored:
        assert all(row[key] == value for key, value in raw[row["endpoint"]].items())
        if row["depth"]:
            assert row["image"] == fingerprint(Path(row["endpoint"]).with_suffix(".ldr"))
            images.add(row["image"])
        else:
            assert row["image"] is None
        for metric, scores in score_tables.items():
            values = scores[row["family"] + "/" + row["image"]] if row["image"] else None
            missing = not row["image"] or (metric == "dino" and not references[row["family"]]["image"])
            if missing:
                assert values is None and row[metric] is None
            else:
                assert len(values) == 2 and np.isfinite(values).all()
                assert row[metric] == float(np.mean(values))
        assert row["checked_vqa"] == (row["vqa"] if row["nominal"] else 0.)
    assert all((visual / "views" / image / f"{side}.png").is_file()
               for image in images for side in ("front", "back"))


def verify_saved_blocks(binding):
    cohort = read(PRIMARY / WIDE / "dev_cohort.json")
    cases = cohort["cases"]
    assert len(cases) == len({case["id"] for case in cases}) == len({case["family"] for case in cases}) == 94
    policies = pinned_policies()
    for parent, deck, expected_count in BLOCKS:
        count = 0
        for regime in dict.fromkeys(spec.regime for spec in deck):
            root = parent / regime
            specs = [spec for spec in deck if spec.regime == regime]
            assert read(root / "dev_cohort.json") == cohort
            assert read(root / "registration.json") == dict(
                cohort_role="sealed_confirmation_94", source_cohort_sha256=binding["source_cohort_sha256"],
                reference="bricknet_sft", limits=LIMITS, seeds=list(SEEDS), mode="interleaved",
                deck=[list(spec) for spec in specs], adapters={spec.name: policies[spec.name][1] for spec in specs},
                root_routes={}, input_sha256={str(path): MANIFEST[str(path)] for path in (TABLE, PROFILES)},
            )
            mechanics = {spec.name: spec.mechanics for spec in specs}
            verify_visual_cache(root, specs, cohort)
            archived = {Path(vis["endpoint"]) for vis, _ in verify_scored_regime(root, list(mechanics), mechanics_map=mechanics)}
            assert archived == {path.resolve() for path in (root / "memory_pilot").glob("*/*/*.json")}
            count += len(archived)
        assert count == expected_count, (parent, count)


def proposal_occurrences(row):
    groups = defaultdict(list)
    draws_total = 0
    for i, receipt in enumerate(row["menus"]):
        if receipt["mode"] != "proposal_batch":
            continue
        key = receipt["prefix"], receipt["width"]
        payload = json.dumps(receipt["draws"], ensure_ascii=False, separators=(",", ":")).encode()
        if groups[key] and groups[key][0][1] != payload:
            raise ValueError(f"Within-run repeated-key conflict at menu {i}")
        groups[key].append((i, payload))
        draws_total += len(receipt["draws"])
    assert sum(map(len, groups.values())) == row["model_calls"]
    assert draws_total == row["draws"]
    return groups


def compare_occurrences(fixed, reference):
    shared = fixed.keys() & reference.keys()
    if ("", 4) not in shared:
        raise ValueError("Missing matched width-four root proposal")
    for key in shared:
        if fixed[key][0][1] != reference[key][0][1]:
            raise ValueError(f"Shared-key payload conflict at menus {fixed[key][0][0]}, {reference[key][0][0]}")
    return shared


def verify_checker():
    def fixture(*draws):
        return dict(model_calls=len(draws), draws=len(draws),
                    menus=[dict(mode="proposal_batch", prefix="", width=4, draws=[{"text": draw}]) for draw in draws])

    twice = proposal_occurrences(fixture("same", "same"))
    key = "", 4
    assert len(twice[key]) == 2 and compare_occurrences(twice, proposal_occurrences(fixture("same"))) == {key}
    try:
        proposal_occurrences(fixture("same", "different"))
    except ValueError as failure:
        assert "Within-run" in str(failure)
    else:
        raise AssertionError("Conflicting repeat accepted")
    try:
        compare_occurrences(twice, proposal_occurrences(fixture("different")))
    except ValueError as failure:
        assert "Shared-key" in str(failure)
    else:
        raise AssertionError("Conflicting shared key accepted")


def parity_receipts():
    def selected(root, arms):
        return {(vis["family"], vis["seed"]): (vis, row)
                for vis, row in verify_scored_regime(root, arms, mechanics_map=dict.fromkeys(arms, True))
                if vis["arm"] == BASE_REF}

    fixed = selected(INFERENCE / FIXED, [BASE_REF])
    reference = selected(PRIMARY / WIDE, [BASE_REF, MIXED])
    assert len(fixed) == len(reference) == 188 and fixed.keys() == reference.keys()
    totals = Counter()
    pairs = []
    for family, seed in sorted(fixed):
        f_vis, f_row = fixed[family, seed]
        r_vis, r_row = reference[family, seed]
        assert f_row["caption"] == r_row["caption"] and f_row["native_first"] and r_row["native_first"]
        assert not f_row["root_select"] and r_row["root_select"]
        left, right = proposal_occurrences(f_row), proposal_occurrences(r_row)
        shared = compare_occurrences(left, right)
        counts = Counter(
            matched_roots=1, shared_keys=len(shared),
            fixed_shared_occurrences=sum(len(left[key]) for key in shared),
            reference_shared_occurrences=sum(len(right[key]) for key in shared),
            fixed_repeated_keys=sum(len(rows) > 1 for rows in left.values()),
            reference_repeated_keys=sum(len(rows) > 1 for rows in right.values()),
            fixed_only_keys=len(left.keys() - right.keys()),
            reference_only_keys=len(right.keys() - left.keys()),
            fixed_total_invocations=f_row["model_calls"], reference_total_invocations=r_row["model_calls"],
            shared_keys_with_different_multiplicity=sum(len(left[key]) != len(right[key]) for key in shared),
        )
        totals.update(counts)
        batches = []
        for prefix, width in sorted(left.keys() | right.keys()):
            key = prefix, width
            l, r = left.get(key, []), right.get(key, [])
            batches.append(dict(prefix_sha256=sha256(prefix.encode()).hexdigest(), width=width,
                                payload_sha256=sha256((l or r)[0][1]).hexdigest(),
                                fixed_menu_indices=[i for i, _ in l], reference_menu_indices=[i for i, _ in r]))
        pairs.append(dict(family=family, seed=seed,
                          fixed_endpoint_sha256=f_vis["endpoint_sha256"], reference_endpoint_sha256=r_vis["endpoint_sha256"],
                          counts=dict(counts), proposal_keys=batches))
    assert totals == dict(
        matched_roots=188, shared_keys=919, fixed_shared_occurrences=921, reference_shared_occurrences=921,
        fixed_repeated_keys=2, reference_repeated_keys=2, fixed_only_keys=78, reference_only_keys=349,
        fixed_total_invocations=999, reference_total_invocations=1270, shared_keys_with_different_multiplicity=0,
    ), totals
    return dict(counts=dict(totals), within_key_conflicts=0, cross_arm_conflicts=0, pairs=pairs)


def stage32_tables():
    native, native_summaries = collect_block(NATIVE, NATIVE_DECK, evaluate_visuals=False)
    inference, inference_summaries = collect_block(INFERENCE, INFERENCE_DECK, evaluate_visuals=False)
    primary, _ = collect_block(PRIMARY, PRIMARY_DECK, evaluate_visuals=False)
    contrasts = {
        f"native_w1_mixed_minus_{arm}": differences(native["native_w1"][MIXED], native["native_w1"][arm])
        for arm in (BASE_REF, WINNER, COLLISION)
    }
    contrasts["native_w4_mixed_minus_base_ref"] = differences(native["native_w4"][MIXED], native["native_w4"][BASE_REF])
    for regime, controls in inference.items():
        for control, group in controls.items():
            contrasts[f"{regime}_{control}_minus_reference_w4"] = differences(group, primary[WIDE][BASE_REF])
            for width in (WIDE, NARROW):
                contrasts[f"{width}_mixed_minus_{regime}_{control}"] = differences(primary[width][MIXED], group)
    assert sum(len(group) for block in (native, inference) for arms in block.values() for group in arms.values()) == 2068
    return {**native_summaries, **inference_summaries}, contrasts


def main():
    require_paused_state()
    verify_checker()
    binding = verify_registrations()
    before = input_manifest()
    plan = PLAN.read_text()
    assert plan.count(ADDENDUM) == 1
    addendum = ADDENDUM + plan.split(ADDENDUM, 1)[1]
    verify_saved_blocks(binding)
    print("Verified 2,820 endpoint and score records from the cached artifacts.", flush=True)
    parity = parity_receipts()
    print("Verified 188 root matches and all 919 shared keys.", flush=True)
    summaries, contrasts = stage32_tables()
    with TemporaryDirectory(prefix=".stage32_recovery_", dir=BASELINES) as scratch:
        path = Path(scratch)
        save(path / INPUT_RECEIPT, dict(saved_file_count=len(before), input_sha256=before))
        parity.update(
            binding=binding, input_manifest_sha256=fingerprint(path / INPUT_RECEIPT),
            input_manifest=INPUT_RECEIPT, invocation="Stage 3.2 recovery from saved artifacts only",
            generation_calls=0, visual_scorer_calls=0, geometry_or_load_replay_calls=0,
            program={"path": str(Path(__file__).resolve().relative_to(Path.cwd())), "sha256": fingerprint(Path(__file__))},
            approved_addendum={"path": str(PLAN), "protocol_sha256_at_recovery": fingerprint(PLAN),
                               "section_sha256": sha256(addendum.encode()).hexdigest(), "text": addendum},
            original_failure={"log": str(OUT / "stage32_baselines.log"),
                              "assertion": "assert key not in result", "location": "week3_common.py:503"},
        )
        save(path / PARITY_RECEIPT, parity)
        write_results(
            path, "PhysBrick Week 3 · Native and inference controls", summaries, contrasts,
            observations=["Recovered from saved endpoints and cached visual scores under the approved parity addendum.",
                          "Fixed-root and root-selection arms matched on all 919 distinct shared run-level keys "
                          "and all 921 shared occurrences per arm. Both logged calls at each repeated key remain in the costs.",
                          "Cross-block wall-clock comparisons are descriptive.",
                          "[Parity recovery receipt](parity_recovery.json) · [Saved artifact hashes](parity_recovery_inputs.json)"],
            run_counts={"native": 1128, "inference": 940}, identical_shared_root_control_batches=919,
            parity_recovery_sha256=fingerprint(path / PARITY_RECEIPT),
        )
        assert input_manifest() == before
        require_paused_state()
        for name in DELIVERABLES:
            os.link(path / name, BASELINES / name)
    assert input_manifest() == before and verify_registrations() == binding
    print(f"Published recovered Stage 3.2 results at {BASELINES / 'REPORT.md'}.", flush=True)


if __name__ == "__main__":
    main()

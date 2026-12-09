"""Run all seven Week 3 preflight checks on exposed DEV or synthetic fixtures."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

from controller import replay
from e2brick_plus.articulated_physics import articulated_joint, check_articulated_realization
from e2brick_plus.physics_bricknet import prepare_assembly
from e2brick_plus.thesis_physics import thesis_profile
from stage31_primary import decide_tier
from test_stage23c import require_tests
from week3_common import (BASE_REF, DEV, FIXED, GEOMETRY, MIXED, NARROW, OUT, SCORER_MODELS, SEALED, WIDE,
                          assert_proposal_parity, assert_replay_parity, catalogue_arm, endpoint_path,
                          fingerprint, load_endpoint_checked, load_sealed_cohort, paired_bootstrap_did,
                          paired_bootstrap_diff, pinned_policies, read, release_models, replay_with_physics_params,
                          require_preflight_receipt, run_interleaved_block, runner_hashes, save,
                          score_and_collect_regime, verify_frozen_manifest)


ARCHIVED_DEV = (OUT.parent / "physbrick_startup_width_20261209/stage_dev_eval"
                / WIDE / "memory_pilot" / MIXED / "0")


def guard_seal():
    attempts = []

    def deny_sealed_open(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if path.name == SEALED.name:
                attempts.append(str(path))
                raise RuntimeError("Preflight attempted to open the sealed cohort")

    sys.addaudithook(deny_sealed_open)
    return attempts


def assert_sealed_lock():
    try:
        load_sealed_cohort(False, out_dir=OUT)
    except PermissionError as exc:
        assert "SEALED" in str(exc)
    else:
        raise AssertionError("Missing authorization did not close the seal")


def synthetic_row(source, status):
    row = deepcopy(source)
    assert row["depth"] > 0 and row["checks"] == 0
    depth = row["depth"]
    if status == "EMPTY":
        row.update(program="", depth=0, trace=[], menus=[], rotation=None, replay=[],
                   placements=0, checks=0, draws=0, geometry_calls=0, model_calls=0, decoder_seconds=0.,
                   offline_audit={"status": "EMPTY", "depth_checked": 0, "first_failing_depth": None,
                                  "reason": None, "geometry_calls": 0, "checks": 0, "seconds": 0.})
        row.pop("offline_geometry", None)
    elif status == "PASS":
        row.update(replay=[{"geometry": "PASS", "load": {"status": "PASS"}} for _ in range(depth)],
                   offline_audit={"status": "PASS", "depth_checked": depth, "first_failing_depth": None,
                                  "reason": None, "geometry_calls": depth, "checks": depth, "seconds": 0.})
        row.pop("offline_geometry", None)
    else:
        reason = "synthetic_failure" if status == "FAIL" else "synthetic_unknown"
        row.update(replay=[{"geometry": "PASS", "load": {"status": status, "reason": reason}}]
                   + [{"geometry": "NOT_RUN", "accepted": False} for _ in range(depth - 1)],
                   offline_audit={"status": status, "depth_checked": 1, "first_failing_depth": 1,
                                  "reason": reason, "geometry_calls": 1, "checks": 1, "seconds": 0.},
                   offline_geometry={"calls": depth, "seconds": 0.})
    return row


def write_fixture_row(path, row, source):
    save(path, row)
    if row["depth"]:
        shutil.copyfile(source.with_suffix(".ldr"), path.with_suffix(".ldr"))


def test_endpoint_states(root, case, source):
    row = read(source)
    for status in ("PASS", "FAIL", "UNKNOWN", "EMPTY"):
        sample = synthetic_row(row, status)
        path = root / f"{status}.json"
        write_fixture_row(path, sample, source)
        verified = load_endpoint_checked(path, case, 0, mechanics_online=False)
        assert verified["offline_audit"]["status"] == status
        if status in {"FAIL", "UNKNOWN"}:
            save(path, sample | {"mechanics_online": True})
            try:
                load_endpoint_checked(path, case, 0, mechanics_online=True)
            except AssertionError:
                continue
            raise AssertionError(f"Online mechanics accepted an offline {status} fixture")


class FixtureInterruption(Exception):
    pass


def run_fixture(root, cases):
    specs = tuple(catalogue_arm(regime, BASE_REF) for regime in (WIDE, FIXED, GEOMETRY))
    source = root / "exposed_dev_fixture.json"
    save(source, {"cases": cases})
    models = {}

    def interrupt(i, case):
        assert i == 0 and case["id"] == "P01"
        raise FixtureInterruption

    def run(hook=None):
        run_interleaved_block(root, source, "bricknet_sft", specs, pinned_policies(), models,
                              cohort_role="exposed_dev_preflight", seeds=(0,), after_case=hook)

    try:
        try:
            run(interrupt)
        except FixtureInterruption:
            pass
        else:
            raise AssertionError("Expected a simulated interruption")
        completed = {endpoint_path(root / spec.regime, BASE_REF, cases[0], 0) for spec in specs}
        before = {path: (path.stat().st_mtime_ns, fingerprint(path)) for path in completed}
        assert not any(endpoint_path(root / spec.regime, BASE_REF, cases[1], 0).exists() for spec in specs)
        run()
        assert before == {path: (path.stat().st_mtime_ns, fingerprint(path)) for path in completed}
    finally:
        release_models(models)

    shared_batches = 0
    files = {}
    for case in cases:
        files[case["id"]] = {spec.regime: endpoint_path(root / spec.regime, BASE_REF, case, 0) for spec in specs}
        rows = {spec.regime: load_endpoint_checked(files[case["id"]][spec.regime], case, 0, mechanics_online=spec.mechanics)
                for spec in specs}
        assert rows[GEOMETRY]["checks"] == 0
        assert rows[FIXED]["native_first"] and not rows[FIXED]["root_select"]
        shared_batches += assert_proposal_parity(rows[WIDE], rows[FIXED])
    return specs, files, shared_batches


def score_fixture(root, cases, specs, files):
    """Use seed-1 mirrors solely to satisfy the frozen visual fixture loader."""
    deck = [spec._replace(regime="visual", name=spec.regime) for spec in specs]
    statuses = ("PASS", "FAIL", "UNKNOWN", "EMPTY")
    deck.extend(catalogue_arm(GEOMETRY, f"fixture_{status.lower()}")._replace(regime="visual") for status in statuses)
    arms = {spec.name: spec.mechanics for spec in deck}
    save(root / "dev_cohort.json", {"cases": cases})
    save(root / "registration.json", dict(cohort_role="exposed_dev_scoring_fixture", seed_1_is_a_test_mirror=True,
                                          deck=deck, adapters={arm: None for arm in arms}, root_routes={}))
    for case in cases:
        for spec in specs:
            source = files[case["id"]][spec.regime]
            row = read(source) | {"arm": spec.regime}
            for seed in (0, 1):
                path = endpoint_path(root, spec.regime, case, seed)
                write_fixture_row(path, row | {"seed": seed}, source)
        geometry_source = files[case["id"]][GEOMETRY]
        geometry_row = read(geometry_source)
        assert geometry_row["depth"] > 0, "Nonempty exposed geometry fixture is required"
        for status in statuses:
            arm = f"fixture_{status.lower()}"
            row = synthetic_row(geometry_row, status) | {"arm": arm}
            for seed in (0, 1):
                path = endpoint_path(root, arm, case, seed)
                write_fixture_row(path, row | {"seed": seed}, geometry_source)
    groups, summaries = score_and_collect_regime(root, list(arms), mechanics_map=arms)
    assert all(len(group) == 4 for group in groups.values())
    for status in statuses:
        group = groups[f"fixture_{status.lower()}"]
        assert summaries[f"fixture_{status.lower()}"]["offline_audit"][status] == 4
        for row in group.values():
            for metric in SCORER_MODELS:
                assert row[f"checked_{metric}"] == (row[f"raw_{metric}"] if status == "PASS" else (0., 1))
    assert all((root / "visual" / f"{metric}.json").is_file() for metric in SCORER_MODELS)
    return sum(map(len, groups.values()))


def test_physics():
    profile = thesis_profile()
    resources = Path("data/resources")
    assert (profile["strength_scale"], profile["friction"]) == (1., .5)
    found = {}
    for path in sorted(ARCHIVED_DEV.glob("P*.json")):
        row = read(path)
        if row["depth"] < 2:
            continue
        state, _ = replay(row["program"], row["rotation"], mechanics=False)
        for index, edge in enumerate(state.graph.edges):
            family = str(edge["family"])
            key = "stud" if family == "stud" else "non_stud"
            if key not in found:
                args = (state.graph, edge, state.graph.transforms, np.zeros(3))
                nominal = articulated_joint(*args, profile, index)
                half = articulated_joint(*args, profile | {"strength_scale": .5}, index)
                assert any(nominal.lower) and any(nominal.upper)
                np.testing.assert_array_equal(np.asarray(nominal.lower) * .5, half.lower)
                np.testing.assert_array_equal(np.asarray(nominal.upper) * .5, half.upper)
                found[key] = {"edge_family": family, "dev_case": path.stem}
        if len(found) == 2:
            break
    assert found.keys() == {"stud", "non_stud"}
    for case in ("P01", "P02"):
        row = read(ARCHIVED_DEV / f"{case}.json")
        result = replay_with_physics_params(row["program"], row["rotation"])
        assert_replay_parity(result, row["offline_audit"])
        for strength, friction in ((.5, .5), (1.5, .5), (1., .25), (1., .75)):
            result = replay_with_physics_params(row["program"], row["rotation"], strength_scale=strength, friction=friction)
            assert result["status"] in {"PASS", "FAIL", "UNKNOWN"}
        state, _ = replay(row["program"], row["rotation"], mechanics=False)
        for friction in (.25, .5, .75):
            model, receipt = prepare_assembly(state.graph, resources, profile | {"friction": friction},
                                              joint_builder=articulated_joint,
                                              realization_checker=check_articulated_realization)
            assert model is not None and model["contacts"], receipt
            assert all(contact.friction == friction for contact in model["contacts"] + model["body_contacts"])
    return found


def test_bootstrap_and_tiers():
    keys = [(family, seed) for family in ("a", "b", "c") for seed in (0, 1)]
    def group(slope, offset):
        return {k: {"vqa": (offset + slope * i, 1)} for i, k in enumerate(keys)}

    a, b, c, d = group(2., 3.), group(1., 2.), group(1., 4.), group(0., 0.)
    delta = paired_bootstrap_diff(a, b, "vqa")
    assert delta == paired_bootstrap_diff(a, b, "vqa") and delta["families"] == 3 and delta["delta"] == 3.5
    did = paired_bootstrap_did(a, b, c, d, "vqa")
    assert did == paired_bootstrap_did(a, b, c, d, "vqa")
    np.testing.assert_allclose(did["interval"], [-3., -3.], rtol=0, atol=1e-12)
    assert did["delta"] == -3.
    def metrics(vqa, cost):
        return dict(metrics={k: {"mean": value} for k, value in
                             {"checked_vqa": vqa, "all_prefix_pass": 1., "draws": cost,
                              "placements": cost, "checks": cost, "seconds": cost}.items()},
                    offline_audit=dict(FAIL=0, UNKNOWN=0))

    examples = {WIDE: {BASE_REF: metrics(.5, 2.)}, NARROW: {MIXED: metrics(.5, 1.), BASE_REF: metrics(.45, 1.)}}
    for delta, lower, tier in ((0., -.01, 1), (0., -.02, 2), (-.015, -.04, 3)):
        assert decide_tier(examples, dict(delta=delta, interval=[lower, .02]))["tier"] == tier


def main():
    attempts = guard_seal()
    receipt = OUT / "stage30_preflight.json"
    if receipt.exists():
        require_preflight_receipt()
        print("Stage 3.0 already passed with current hashes", flush=True)
        return
    manifest = verify_frozen_manifest()
    runners = runner_hashes()
    print("[1/7] Frozen manifest and scorer snapshots verified", flush=True)
    require_tests()
    print("[2/7] Stage 2.3c regression suite passed", flush=True)
    assert_sealed_lock()
    print("[3/7] Seal lock rejected access before reading the cohort", flush=True)
    cases = [case for case in read(DEV)["cases"] if case["id"] in {"P01", "P02"}]
    assert [case["id"] for case in cases] == ["P01", "P02"]
    scratch = OUT / "preflight_smoke"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        specs, files, shared_batches = run_fixture(root / "generation", cases)
        test_endpoint_states(root / "loader", cases[0], files["P01"][GEOMETRY])
        print("[4/7] Geometry-only loader accepted all four audit states", flush=True)
        score_rows = score_fixture(root / "scoring", cases, specs, files)
        print("[5/7] DEV interruption/resume, fixed-root parity, and all visual scores passed", flush=True)
    scratch.rmdir()
    edges = test_physics()
    print("[6/7] Stud and non-stud capacity scaling, contact friction, and nominal replay verified", flush=True)
    test_bootstrap_and_tiers()
    print("[7/7] Family bootstrap and registered result tiers verified", flush=True)
    assert not attempts and manifest == verify_frozen_manifest() and runners == runner_hashes()
    save(receipt, dict(
        passed=True, confirmation_access="NONE_IN_THIS_EXECUTION", tests_passed=7,
        manifest_sha256=manifest, runner_sha256=runners, scorer_models=SCORER_MODELS,
        dev_fixture={"cases": ["P01", "P02"], "generated_seed": 0, "generated_endpoints": 6,
                     "endpoints_reused_on_resume": 3, "identical_shared_proposal_batches": shared_batches,
                     "visual_fixture_rows": score_rows, "seed_1_is_a_scoring_only_mirror": True},
        geometry_only_fixture_states=["PASS", "FAIL", "UNKNOWN", "EMPTY"], strength_scale_edges=edges,
        nominal_replay_dev_endpoints=2, sealed_open_attempts=len(attempts),
    ))
    require_preflight_receipt()
    print(f"Stage 3.0 passed. Verification receipt: {receipt}", flush=True)


if __name__ == "__main__":
    main()

"""Finish the Stage 3.3 analysis after the saved linked-retrieval reporting error."""

from pathlib import Path
from unittest.mock import patch

from recover_stage32 import input_manifest, verify_registrations, verify_visual_cache
from stage31_primary import DECK as PRIMARY_DECK
from stage33_secondary import RETRIEVAL_BLOCK, RETRIEVAL_DECK, RETRIEVAL_REGIME, ROUTING_BLOCK, sensitivity, visual_exports
import week3_common as common
from week3_common import (
    BASELINES, MIXED, OUT, PASS_STATES, PRIMARY, SECONDARY, WIDE, collect_block,
    differences, fingerprint, read, save, verify_scored_regime, write_results,
)


ORIGINAL_LOG = OUT / "stage33_secondary.log"
RECOVERY = SECONDARY / "summary_recovery.json"
SOURCE_COUNTER = common.committed_sources
REGIME = RETRIEVAL_BLOCK / RETRIEVAL_REGIME


def linked_event(event):
    if not event["committed"] or event["source"] != "linked_memory":
        return False
    assert event.get("donor") and len(event["actions"]) == len(event["steps"]) == 2
    for action, step in zip(event["actions"], event["steps"]):
        assert step["action"] == action
        assert step["accepted"] and step["geometry"] == step["load"]["status"] == "PASS"
    return True


def count_linked_placements(row):
    trace = [event | {"source": "linked_memory+linked_memory"} if linked_event(event) else event
             for event in row["trace"]]
    return SOURCE_COUNTER(row | {"trace": trace})


def retrieval_archive():
    paths = [*REGIME.rglob("*"), SECONDARY / "stage_registration.json", ORIGINAL_LOG]
    return {str(path): fingerprint(path) for path in sorted(paths) if path.is_file()}


def main():
    for path in (RECOVERY, SECONDARY / "physics_sensitivity.json", SECONDARY / "results.json",
                 SECONDARY / "REPORT.md", SECONDARY / "blind_audit", ROUTING_BLOCK, OUT / "verification.json"):
        if path.exists():
            raise FileExistsError(f"Expected unpublished Stage 3.3 analysis: {path}")
    log = ORIGINAL_LOG.read_text()
    assert log.strip().splitlines()[-1] == "Stage 3.3 exit code 1"
    assert "committed = committed_sources(row)" in log and "AssertionError: {'source': 'linked_memory'" in log
    binding = verify_registrations()
    base_archive = read(BASELINES / "parity_recovery_inputs.json")["input_sha256"]
    assert input_manifest() == base_archive
    prereqs = {str(folder / "results.json"): fingerprint(folder / "results.json") for folder in (PRIMARY, BASELINES)}
    assert read(SECONDARY / "stage_registration.json") == dict(
        cohort_role=binding["cohort_role"], preflight_sha256=binding["preflight_sha256"],
        unseal_receipt_sha256=binding["unseal_receipt_sha256"], prerequisites=prereqs,
        options={"include_root_routing": False},
    )
    archived = retrieval_archive()
    cohort = read(PRIMARY / WIDE / "dev_cohort.json")
    assert read(REGIME / "dev_cohort.json") == cohort
    assert read(REGIME / "registration.json")["source_cohort_sha256"] == binding["source_cohort_sha256"]
    verify_visual_cache(REGIME, RETRIEVAL_DECK, cohort)
    arms = [spec.name for spec in RETRIEVAL_DECK]
    rows = list(verify_scored_regime(REGIME, arms, mechanics_map=dict.fromkeys(arms, True)))
    assert len(rows) == 376
    assert {Path(vis["endpoint"]) for vis, _ in rows} == {
        path.resolve() for path in (REGIME / "memory_pilot").glob("*/*/*.json")}
    affected = []
    donor_commits = dict.fromkeys(arms, 0)
    for vis, row in rows:
        for i, event in enumerate(row["trace"]):
            donor_commits[row["arm"]] += bool(event["committed"] and "donor" in event)
            if linked_event(event):
                affected.append(dict(case=Path(vis["endpoint"]).stem, seed=row["seed"], arm=row["arm"],
                                     endpoint_sha256=vis["endpoint_sha256"], trace_index=i, actions=2, donor_commits=1))
    assert len(affected) == 1
    assert (affected[0]["case"], affected[0]["seed"], affected[0]["arm"]) == ("C85", 1, "retrieval_sequence")
    with patch.object(common, "committed_sources", count_linked_placements):
        retrieval, summaries = collect_block(RETRIEVAL_BLOCK, RETRIEVAL_DECK, evaluate_visuals=False)
    for arm in arms:
        assert summaries[RETRIEVAL_REGIME][arm]["metrics"]["committed_retrieval"]["numerator"] == donor_commits[arm]
    primary, _ = collect_block(PRIMARY, PRIMARY_DECK, evaluate_visuals=False)
    contrasts = {f"{arm}_minus_retrieval_off": differences(group, primary[WIDE][MIXED])
                 for arm, group in retrieval[RETRIEVAL_REGIME].items()}
    print("Recovered 376 scored retrieval endpoints. Verified one linked-memory event with two accepted actions.", flush=True)
    physics = sensitivity()
    print("Passed the registered nominal parity checks across 940 saved assemblies.", flush=True)
    exports = visual_exports(cohort)
    lines = ["## Secondary strength and friction replay",
             "| Arm | Setting | PASS | FAIL | UNKNOWN | EMPTY |", "|---|---|---:|---:|---:|---:|"]
    for arm, settings in physics.items():
        for setting, counts in settings.items():
            values = " | ".join(str(counts[status]) for status in PASS_STATES)
            lines.append(f"| {arm} | {setting} | {values} |")
    assert retrieval_archive() == archived and input_manifest() == base_archive
    write_results(
        SECONDARY, "PhysBrick Week 3 · Secondary analyses", summaries, contrasts,
        observations=["Recovered the retrieval summary from cached scores. One linked-memory commit supplied two "
                      "placements and contributed one donor commit.", "Cross-block timing is descriptive.",
                      "\n".join(lines), "[Stage 3.3 recovery receipt](summary_recovery.json)"],
        physics_sensitivity=physics, visual_exports=exports, runs=dict(retrieval=376, root_routing=0),
    )
    save(RECOVERY, dict(
        passed=True, endpoint_generation_calls=0, visual_scorer_calls=0, nominal_sensitivity_parity=940,
        affected=affected, donor_commits=donor_commits, original_failure="committed_sources linked_memory arity",
        program={"path": str(Path(__file__).resolve().relative_to(Path.cwd())), "sha256": fingerprint(Path(__file__))},
        saved_input_sha256=archived,
        derived_output_sha256={name: fingerprint(SECONDARY / name) for name in
                               ("physics_sensitivity.json", "results.json", "REPORT.md")},
    ))
    assert retrieval_archive() == archived and input_manifest() == base_archive
    print(f"Completed Stage 3.3 from saved artifacts at {SECONDARY / 'REPORT.md'}.", flush=True)


if __name__ == "__main__":
    main()

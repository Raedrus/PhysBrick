"""Finalize Week 3 from saved artifacts under the occurrence-aware parity addendum."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from recover_stage32 import input_manifest, parity_receipts, verify_registrations, verify_visual_cache
from stage31_primary import DECK
from stage32_baselines import INFERENCE, INFERENCE_DECK, NATIVE, NATIVE_DECK
from stage33_secondary import RETRIEVAL_BLOCK, RETRIEVAL_DECK, RETRIEVAL_REGIME, ROUTING_BLOCK
from stage34_finalize import FINAL, latex_tables, update_evidence_index, verify_block, verify_sensitivity
from week3_common import BASELINES, OUT, PRIMARY, SECONDARY, WIDE, fingerprint, read, save


PARITY = BASELINES / "parity_recovery.json"
INPUT_RECEIPT = BASELINES / "parity_recovery_inputs.json"
SECONDARY_LOG = OUT / "stage33_secondary.log"
SECONDARY_RECOVERY = SECONDARY / "summary_recovery.json"
DELIVERABLES = ("REPORT.md", "tables_icml.tex", "verification.json")


def verify_recovered_baselines(binding):
    receipt = read(PARITY)
    inputs = read(INPUT_RECEIPT)
    baselines = read(BASELINES / "results.json")
    assert receipt["binding"] == binding
    assert receipt["input_manifest_sha256"] == fingerprint(INPUT_RECEIPT)
    assert baselines["parity_recovery_sha256"] == fingerprint(PARITY)
    assert baselines["run_counts"] == dict(native=1128, inference=940)
    assert receipt["program"]["sha256"] == fingerprint(Path(receipt["program"]["path"]))
    assert Path(receipt["approved_addendum"]["path"]).read_text().endswith(receipt["approved_addendum"]["text"])
    assert inputs["saved_file_count"] == len(inputs["input_sha256"]) and input_manifest() == inputs["input_sha256"]
    assert receipt["generation_calls"] == receipt["visual_scorer_calls"] == receipt["geometry_or_load_replay_calls"] == 0
    live = parity_receipts()
    assert all(receipt[key] == value for key, value in live.items())
    assert baselines["identical_shared_root_control_batches"] == live["counts"]["shared_keys"] == 919
    return baselines, receipt


def verify_secondary(binding):
    last_line = SECONDARY_LOG.read_text().strip().splitlines()[-1]
    assert last_line == "Stage 3.3 exit code 1", last_line
    receipt = read(SECONDARY_RECOVERY)
    assert receipt["passed"] and receipt["original_failure"] == "committed_sources linked_memory arity"
    assert receipt["endpoint_generation_calls"] == receipt["visual_scorer_calls"] == 0
    assert receipt["nominal_sensitivity_parity"] == 940
    assert receipt["program"]["sha256"] == fingerprint(Path(receipt["program"]["path"]))
    assert receipt["saved_input_sha256"][str(SECONDARY_LOG)] == fingerprint(SECONDARY_LOG)
    assert all(fingerprint(Path(path)) == digest for path, digest in receipt["saved_input_sha256"].items())
    assert all(fingerprint(SECONDARY / name) == digest for name, digest in receipt["derived_output_sha256"].items())
    prereqs = {str(folder / "results.json"): fingerprint(folder / "results.json") for folder in (PRIMARY, BASELINES)}
    assert read(SECONDARY / "stage_registration.json") == dict(
        cohort_role=binding["cohort_role"], preflight_sha256=binding["preflight_sha256"],
        unseal_receipt_sha256=binding["unseal_receipt_sha256"], prerequisites=prereqs,
        options={"include_root_routing": False},
    )
    assert not ROUTING_BLOCK.exists()
    secondary = read(SECONDARY / "results.json")
    assert secondary["runs"] == dict(retrieval=376, root_routing=0)
    root = RETRIEVAL_BLOCK / RETRIEVAL_REGIME
    cohort = read(PRIMARY / WIDE / "dev_cohort.json")
    assert read(root / "dev_cohort.json") == cohort
    assert read(root / "registration.json")["source_cohort_sha256"] == binding["source_cohort_sha256"]
    verify_visual_cache(root, RETRIEVAL_DECK, cohort)
    verify_sensitivity()
    exports = secondary["visual_exports"]
    assert exports["blinded_families"] == 20 and exports["blinded_rows"] == 100
    assert (SECONDARY / "blind_audit/grading_sheet.csv").is_file()
    assert len(read(SECONDARY / "blind_audit_key.json")) == exports["blinded_rows"]
    assert len(list((SECONDARY / "blind_audit/renders").rglob("*.png"))) == 200
    return secondary


def consolidated_report(primary, secondary):
    reports = [
        "# PhysBrick Week 3 · Sealed confirmation",
        f"**Tier {primary['verdict']['tier']} · {primary['verdict']['label']}**",
        "The Stage 2.3c DEV verdict remains on record. This report covers the separately authorized frozen comparison.",
        "## Primary and key secondary results", (PRIMARY / "REPORT.md").read_text(),
        "## Main-table baselines and controls", (BASELINES / "REPORT.md").read_text().replace(
            "(parity_recovery.json)", "(stage32_baselines/parity_recovery.json)"
        ).replace("(parity_recovery_inputs.json)", "(stage32_baselines/parity_recovery_inputs.json)"),
        "## Secondary thesis and sensitivity analyses", (SECONDARY / "REPORT.md").read_text().replace(
            "(summary_recovery.json)", "(stage33_secondary/summary_recovery.json)"
        ),
        f"The blinded packet contains {secondary['visual_exports']['blinded_families']} families. Grading is a separate deliverable.",
        "[Verification](verification.json) · [LaTeX tables](tables_icml.tex) · [Preflight](stage30_preflight.json) · "
        "[Parity recovery](stage32_baselines/parity_recovery.json) · [Original execution log](sequence.log)",
    ]
    return "\n\n".join(reports) + "\n"


def main():
    if FINAL.exists() or any((OUT / name).exists() for name in DELIVERABLES):
        raise FileExistsError("Consolidated Week 3 outputs already exist")
    binding = verify_registrations()
    baselines, parity = verify_recovered_baselines(binding)
    secondary = verify_secondary(binding)
    counts = dict(primary=verify_block(PRIMARY, DECK, 752), native=verify_block(NATIVE, NATIVE_DECK, 1128),
                  inference=verify_block(INFERENCE, INFERENCE_DECK, 940),
                  retrieval=verify_block(RETRIEVAL_BLOCK, RETRIEVAL_DECK, 376))
    assert sum(counts.values()) == 3196
    primary = read(PRIMARY / "results.json")
    verification = dict(
        run_counts=counts, primary_tier=primary["verdict"], count_and_wall_ceiling_violations=0,
        geometry_only_runs=188, geometry_only_online_checks=0,
        mechanics_online_runs=sum(counts.values()) - 188, offline_replay_failures_mechanics_online=0,
        nominal_sensitivity_parity=940, fixed_root_shared_batches_identical=parity["counts"]["shared_keys"],
        fixed_root_shared_occurrences_per_arm=parity["counts"]["fixed_shared_occurrences"],
        stage30_preflight_sha256=binding["preflight_sha256"], unseal_receipt_sha256=binding["unseal_receipt_sha256"],
        parity_recovery_sha256=fingerprint(PARITY), parity_recovery_input_manifest_sha256=fingerprint(INPUT_RECEIPT),
        secondary_summary_recovery_sha256=fingerprint(SECONDARY_RECOVERY),
    )
    registration = dict(
        cohort_role=binding["cohort_role"], preflight_sha256=binding["preflight_sha256"],
        unseal_receipt_sha256=binding["unseal_receipt_sha256"], options={"artifact_only": True},
        prerequisites={str(folder / "results.json"): fingerprint(folder / "results.json")
                       for folder in (PRIMARY, BASELINES, SECONDARY)},
        recovery_binding={"receipt": str(PARITY), "sha256": fingerprint(PARITY)},
        secondary_recovery_binding={"receipt": str(SECONDARY_RECOVERY), "sha256": fingerprint(SECONDARY_RECOVERY)},
        finalizer={"path": str(Path(__file__).resolve().relative_to(Path.cwd())), "sha256": fingerprint(Path(__file__))},
    )
    with TemporaryDirectory(prefix=".stage34_recovery_", dir=OUT) as scratch:
        prepared = Path(scratch)
        save(prepared / "verification.json", verification)
        (prepared / "REPORT.md").write_text(consolidated_report(primary, secondary))
        (prepared / "tables_icml.tex").write_text(latex_tables(primary["arms"], baselines["arms"]))
        save(prepared / "stage_registration.json", registration)
        assert input_manifest() == read(INPUT_RECEIPT)["input_sha256"]
        FINAL.mkdir(exist_ok=False)
        os.link(prepared / "stage_registration.json", FINAL / "stage_registration.json")
        for name in DELIVERABLES:
            os.link(prepared / name, OUT / name)
    update_evidence_index()
    print(f"Finalized Week 3 from {sum(counts.values()):,} saved endpoints at {OUT / 'REPORT.md'}.", flush=True)


if __name__ == "__main__":
    main()

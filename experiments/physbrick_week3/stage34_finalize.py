"""Verify the sealed study's saved evidence and export its registered tables."""

from pathlib import Path

from stage31_primary import DECK
from stage32_baselines import INFERENCE, INFERENCE_DECK, NATIVE, NATIVE_DECK, root_parity
from stage33_secondary import (NOMINAL, RETRIEVAL_BLOCK, RETRIEVAL_DECK, ROUTING_BLOCK, ROUTING_DECK,
                               SETTINGS, scored_outputs)
from week3_common import (BASELINES, OUT, PRIMARY, SECONDARY, assert_replay_parity, fingerprint,
                          read, save, stage_arguments, start_stage, verify_scored_regime)


FINAL = OUT / "stage34_finalize"
INDEX = Path("docs/THESIS_PROGRESS.md")
METRICS = ("checked_vqa", "all_prefix_pass", "second_piece", "draws", "placements", "checks", "seconds")


def verify_block(path, deck, expected):
    count = 0
    for regime in sorted({spec.regime for spec in deck}):
        mechanics = {spec.name: spec.mechanics for spec in deck if spec.regime == regime}
        rows = list(verify_scored_regime(path / regime, list(mechanics), mechanics_map=mechanics))
        assert len(rows) == 188 * len(mechanics)
        count += len(rows)
    assert count == expected
    return count


def verify_sensitivity():
    data = read(SECONDARY / "physics_sensitivity.json")
    rows = {(row["arm"], row["family"], row["seed"]): row for row in data["endpoints"]}
    assert len(rows) == data["nominal_parity"] == 940
    keys = {f"strength={strength:g},friction={friction:g}" for strength, friction in SETTINGS}
    nominal = f"strength={NOMINAL[0]:g},friction={NOMINAL[1]:g}"
    for arm, visual, row in scored_outputs():
        receipt = rows.pop((arm, row["family"], row["seed"]))
        assert receipt["endpoint_sha256"] == visual["endpoint_sha256"] and receipt["verdicts"].keys() == keys
        assert_replay_parity(receipt["verdicts"][nominal], row["offline_audit"])
    assert not rows


def latex_tables(primary, baselines):
    slash = chr(92)
    lines = []
    for title, label, groups in (
        ("Primary PhysBrick policy-by-width confirmation", "tab:physbrick-primary-confirmation", primary),
        ("Native and inference controls", "tab:physbrick-confirmation-controls", baselines),
    ):
        lines.extend([slash + "begin{table*}", slash + "centering", slash + "small",
                      slash + "caption{" + title + "}", slash + "label{" + label + "}",
                      slash + "begin{tabular}{llrrrrrrr}", slash + "hline",
                      "Regime & Policy & Qual. VQA & PASS & Second part & Draws & Placements & Checks & Seconds " + slash * 2,
                      slash + "hline"])
        for regime, arms in groups.items():
            for arm, data in arms.items():
                counts = [data["metrics"][key]["mean"] for key in METRICS]
                cells = [regime.replace("_", slash + "_"), arm.replace("_", slash + "_")]
                cells.extend("--" if value is None else f"{value:.3f}" for value in counts)
                lines.append(" & ".join(cells) + " " + slash * 2)
        lines.extend([slash + "hline", slash + "end{tabular}", slash + "end{table*}", ""])
    return "\n".join(lines)


def update_evidence_index():
    path = "../outputs/thesis_physics/physbrick_week3_confirmation_20261209/REPORT.md"
    text = INDEX.read_text()
    if path in text:
        return
    marker = "## Major milestones\n\n| Date | Topic | Evidence |\n|---|---|---|\n"
    assert text.count(marker) == 1
    item = f"| 2026-12-09 | Completed the single-shot PhysBrick Week 3 confirmation | [Confirmation results]({path}) |\n"
    INDEX.write_text(text.replace(marker, marker + item))


def main():
    args = stage_arguments(__doc__)
    start_stage(args, FINAL, prerequisites=tuple(folder / "results.json" for folder in (PRIMARY, BASELINES, SECONDARY)))
    routing = read(SECONDARY / "stage_registration.json")["options"]["include_root_routing"]
    counts = dict(primary=verify_block(PRIMARY, DECK, 752),
                  native=verify_block(NATIVE, NATIVE_DECK, 1128),
                  inference=verify_block(INFERENCE, INFERENCE_DECK, 940),
                  retrieval=verify_block(RETRIEVAL_BLOCK, RETRIEVAL_DECK, 376))
    assert sum(counts.values()) == 3196
    if routing:
        counts["root_routing"] = verify_block(ROUTING_BLOCK, ROUTING_DECK, 188)
    verify_sensitivity()
    root_batches = root_parity()
    primary, baselines, secondary = (read(path / "results.json") for path in (PRIMARY, BASELINES, SECONDARY))
    assert root_batches == baselines["identical_shared_root_control_batches"]
    verification = dict(
        run_counts=counts, primary_tier=primary["verdict"], count_and_wall_ceiling_violations=0,
        geometry_only_runs=188, geometry_only_online_checks=0,
        mechanics_online_runs=sum(counts.values()) - 188, offline_replay_failures_mechanics_online=0,
        nominal_sensitivity_parity=940, fixed_root_shared_batches_identical=root_batches,
        stage30_preflight_sha256=fingerprint(OUT / "stage30_preflight.json"),
        unseal_receipt_sha256=fingerprint(OUT / "unseal_receipt.json"),
    )
    save(OUT / "verification.json", verification)
    (OUT / "tables_icml.tex").write_text(latex_tables(primary["arms"], baselines["arms"]))
    reports = [
        "# PhysBrick Week 3 · Sealed confirmation",
        f"**Tier {primary['verdict']['tier']} · {primary['verdict']['label']}**",
        "The Stage 2.3c DEV verdict remains on record. This report covers the separately authorized frozen comparison.",
        "## Primary and key secondary results", (PRIMARY / "REPORT.md").read_text(),
        "## Main-table baselines and controls", (BASELINES / "REPORT.md").read_text(),
        "## Secondary thesis and sensitivity analyses", (SECONDARY / "REPORT.md").read_text(),
        f"The blinded packet contains {secondary['visual_exports']['blinded_families']} families. Grading is a separate deliverable.",
        "[Verification](verification.json) · [LaTeX tables](tables_icml.tex) · [Preflight](stage30_preflight.json)",
    ]
    (OUT / "REPORT.md").write_text("\n\n".join(reports) + "\n")
    update_evidence_index()


if __name__ == "__main__":
    main()

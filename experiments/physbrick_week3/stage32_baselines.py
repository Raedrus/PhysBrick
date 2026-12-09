"""Run the registered Native, inference, and post-training controls."""

from stage31_primary import DECK as PRIMARY_DECK
from week3_common import (BASE_REF, BASELINES, COLLISION, FIXED, GEOMETRY, MIXED, NARROW, PRIMARY, SEALED,
                          WIDE, WINNER, assert_proposal_parity, catalogue_arm, collect_block, differences,
                          native_arm, pinned_policies, release_models, run_interleaved_block, stage_arguments,
                          start_stage, verify_scored_regime, write_results)


NATIVE = BASELINES / "native"
INFERENCE = BASELINES / "inference"
NATIVE_DECK = tuple(native_arm("native_w1", arm, 1) for arm in (BASE_REF, WINNER, COLLISION, MIXED)) + (
    native_arm("native_w4", BASE_REF, 4), native_arm("native_w4", MIXED, 4),
)
INFERENCE_DECK = (
    catalogue_arm(GEOMETRY, BASE_REF), catalogue_arm(FIXED, BASE_REF), catalogue_arm(WIDE, WINNER),
    catalogue_arm(NARROW, COLLISION), catalogue_arm(WIDE, COLLISION),
)


def root_parity():
    reference = {(row["family"], row["seed"]): row for vis, row in verify_scored_regime(
        PRIMARY / WIDE, [BASE_REF, MIXED], mechanics_map={BASE_REF: True, MIXED: True}
    ) if vis["arm"] == BASE_REF}
    matched = 0
    for _, row in verify_scored_regime(INFERENCE / FIXED, [BASE_REF], mechanics_map={BASE_REF: True}):
        matched += assert_proposal_parity(row, reference[row["family"], row["seed"]])
    assert len(reference) == 188
    return matched


def main():
    args = stage_arguments(__doc__)
    start_stage(args, BASELINES, prerequisites=(PRIMARY / "results.json",))
    policies = pinned_policies()
    blocks = []
    for folder, specs in ((NATIVE, NATIVE_DECK), (INFERENCE, INFERENCE_DECK)):
        models = {}
        try:
            run_interleaved_block(folder, SEALED, "bricknet_sft", specs, policies, models)
        finally:
            release_models(models)
        blocks.append(collect_block(folder, specs))
    (native, native_summaries), (inference, inference_summaries) = blocks
    primary, _ = collect_block(PRIMARY, PRIMARY_DECK, evaluate_visuals=False)
    shared_batches = root_parity()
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
    summaries = {**native_summaries, **inference_summaries}
    write_results(BASELINES, "PhysBrick Week 3 · Native and inference controls", summaries, contrasts,
                  observations=[f"Fixed-root and root-selection arms matched in all {shared_batches} shared slates.",
                                "Cross-block wall-clock comparisons are descriptive."],
                  run_counts={"native": 1128, "inference": 940}, identical_shared_root_control_batches=shared_batches)


if __name__ == "__main__":
    main()

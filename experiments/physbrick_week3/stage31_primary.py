"""Run the registered primary policy-by-width factorial after authorization."""

from week3_common import (BASE_REF, COSTS, MIXED, NARROW, PRIMARY, SEALED, VQA_MARGIN, WIDE,
                          catalogue_arm, collect_block, differences, paired_bootstrap_did, pinned_policies,
                          release_models, run_interleaved_block, stage_arguments, start_stage, write_results)


DECK = tuple(catalogue_arm(regime, policy) for policy in (BASE_REF, MIXED) for regime in (WIDE, NARROW))
PRIMARY_METRICS = ("checked_vqa", "checked_siglip", "checked_dino", "all_prefix_pass", *COSTS,
                   "placements_per_part", "checks_per_part", "first_proposal_overall_pass", "first_proposal_eq_pass")
TIER_LABELS = {
    1: "Confirmed matched-quality search reduction",
    2: "Point-gate pass with inconclusive matched quality",
    3: "Gate miss with measured quality and cost trade-off",
}


def decide_tier(summaries, vqa):
    narrow = summaries[NARROW][MIXED]["metrics"]
    reference = summaries[WIDE][BASE_REF]["metrics"]
    same_width = summaries[NARROW][BASE_REF]["metrics"]
    audit = summaries[NARROW][MIXED]["offline_audit"]
    stability_ok = narrow["all_prefix_pass"]["mean"] >= reference["all_prefix_pass"]["mean"] - .02
    stability_ok = stability_ok and audit["FAIL"] == audit["UNKNOWN"] == 0
    costs = {key: narrow[key]["mean"] < reference[key]["mean"] for key in COSTS}
    same_width_ok = narrow["checked_vqa"]["mean"] > same_width["checked_vqa"]["mean"]
    point_ok = vqa["delta"] >= VQA_MARGIN
    lower_bound_ok = vqa["interval"][0] >= VQA_MARGIN
    tier = 3
    if stability_ok and all(costs.values()) and same_width_ok and point_ok:
        tier = 1 if lower_bound_ok else 2
    return dict(tier=tier, label=TIER_LABELS[tier], vqa_margin=VQA_MARGIN, stability_ok=stability_ok,
                costs_ok=all(costs.values()), cost_checks=costs, same_width_ok=same_width_ok, point_ok=point_ok,
                lower_bound_ok=lower_bound_ok)


def main():
    args = stage_arguments(__doc__)
    start_stage(args, PRIMARY)
    models = {}
    try:
        run_interleaved_block(PRIMARY, SEALED, "bricknet_sft", DECK, pinned_policies(), models)
    finally:
        release_models(models)
    groups, summaries = collect_block(PRIMARY, DECK)
    mixed_narrow, mixed_wide = groups[NARROW][MIXED], groups[WIDE][MIXED]
    ref_narrow, ref_wide = groups[NARROW][BASE_REF], groups[WIDE][BASE_REF]
    assert all(len(group) == 188 for group in (mixed_narrow, mixed_wide, ref_narrow, ref_wide))
    primary = differences(mixed_narrow, ref_wide, PRIMARY_METRICS)
    contrasts = {
        "primary_combined_frontier": primary,
        "width_by_policy_interaction_did": {
            key: paired_bootstrap_did(mixed_narrow, mixed_wide, ref_narrow, ref_wide, key)
            for key in PRIMARY_METRICS
        },
        "width_effect_reference": differences(ref_narrow, ref_wide, PRIMARY_METRICS),
        "width_effect_dpop": differences(mixed_narrow, mixed_wide, PRIMARY_METRICS),
        "policy_effect_w4r2": differences(mixed_narrow, ref_narrow, PRIMARY_METRICS),
        "policy_effect_w4": differences(mixed_wide, ref_wide, PRIMARY_METRICS),
    }
    verdict = decide_tier(summaries, primary["checked_vqa"])
    write_results(PRIMARY, "PhysBrick Week 3 · Primary confirmation", summaries, contrasts,
                  observations=[f"**Tier {verdict['tier']} · {verdict['label']}**",
                                "The primary contrast is mixed DPOP w4r2 minus BrickNet SFT w4. "
                                "Confidence intervals resample the 94 families with both seeds kept together."],
                  verdict=verdict, run_count=752)


if __name__ == "__main__":
    main()

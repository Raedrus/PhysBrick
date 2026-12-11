# PhysBrick Week 3 · Primary confirmation

**Tier 2 · Point-gate pass with inconclusive matched quality**

The primary contrast is mixed DPOP w4r2 minus BrickNet SFT w4. Confidence intervals resample the 94 families with both seeds kept together.

## physbrick_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.9681 | 0.8351 | 5.9681 | 0.3937 | 0.5363 | 0.4947 | 0.5844 | 27.0213 | 32.8989 | 10.3883 | 1.9436 | 5.5125 | 1.7406 |
| dpop_mixed_mid | 0.9947 | 0.9096 | 6.0851 | 0.4358 | 0.6000 | 0.5106 | 0.6502 | 27.5532 | 31.8989 | 9.3511 | 1.7171 | 5.2421 | 1.5367 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 182 | 0 | 0 | 6 | 1122 | 0 |
| dpop_mixed_mid | 187 | 0 | 0 | 1 | 1144 | 0 |

## physbrick_w4r2

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.9681 | 0.7553 | 4.8085 | 0.3523 | 0.4841 | 0.4876 | 0.5655 | 13.3723 | 28.4574 | 8.5372 | 1.3533 | 5.9181 | 1.7754 |
| dpop_mixed_mid | 0.9947 | 0.8404 | 5.4149 | 0.4049 | 0.5493 | 0.4979 | 0.6611 | 14.5213 | 27.6277 | 8.0745 | 1.4488 | 5.1022 | 1.4912 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 182 | 0 | 0 | 6 | 904 | 0 |
| dpop_mixed_mid | 187 | 0 | 0 | 1 | 1018 | 0 |

## primary_combined_frontier

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| primary_combined_frontier | checked_vqa | 0.0113 | [-0.0269, 0.0502] |
| primary_combined_frontier | checked_siglip | 0.0130 | [-0.0474, 0.0735] |
| primary_combined_frontier | checked_dino | 0.0032 | [-0.0172, 0.0248] |
| primary_combined_frontier | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| primary_combined_frontier | draws | -12.5000 | [-14.5854, -10.4043] |
| primary_combined_frontier | placements | -5.2713 | [-8.1223, -2.4733] |
| primary_combined_frontier | checks | -2.3138 | [-3.0745, -1.5690] |
| primary_combined_frontier | seconds | -0.4948 | [-0.9651, -0.1750] |
| primary_combined_frontier | placements_per_part | -0.4103 | [-1.3352, 0.4576] |
| primary_combined_frontier | checks_per_part | -0.2495 | [-0.3685, -0.1399] |
| primary_combined_frontier | first_proposal_overall_pass | 0.0767 | [0.0359, 0.1175] |
| primary_combined_frontier | first_proposal_eq_pass | 0.0631 | [0.0274, 0.0988] |

## width_by_policy_interaction_did

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| width_by_policy_interaction_did | checked_vqa | 0.0105 | [-0.0202, 0.0413] |
| width_by_policy_interaction_did | checked_siglip | 0.0014 | [-0.0514, 0.0551] |
| width_by_policy_interaction_did | checked_dino | -0.0055 | [-0.0195, 0.0090] |
| width_by_policy_interaction_did | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| width_by_policy_interaction_did | draws | 0.6170 | [-1.4149, 2.6064] |
| width_by_policy_interaction_did | placements | 0.1702 | [-2.5586, 2.8723] |
| width_by_policy_interaction_did | checks | 0.5745 | [-0.0851, 1.2448] |
| width_by_policy_interaction_did | seconds | 0.3219 | [0.0135, 0.7883] |
| width_by_policy_interaction_did | placements_per_part | -0.5456 | [-1.4205, 0.2787] |
| width_by_policy_interaction_did | checks_per_part | -0.0804 | [-0.1983, 0.0343] |
| width_by_policy_interaction_did | first_proposal_overall_pass | 0.0298 | [-0.0059, 0.0655] |
| width_by_policy_interaction_did | first_proposal_eq_pass | 0.0247 | [-0.0107, 0.0588] |

## width_effect_reference

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| width_effect_reference | checked_vqa | -0.0414 | [-0.0673, -0.0161] |
| width_effect_reference | checked_siglip | -0.0522 | [-0.0883, -0.0177] |
| width_effect_reference | checked_dino | -0.0071 | [-0.0185, 0.0037] |
| width_effect_reference | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| width_effect_reference | draws | -13.6489 | [-15.3404, -11.9149] |
| width_effect_reference | placements | -4.4415 | [-6.6650, -2.1807] |
| width_effect_reference | checks | -1.8511 | [-2.4362, -1.2660] |
| width_effect_reference | seconds | -0.5903 | [-1.0509, -0.3033] |
| width_effect_reference | placements_per_part | 0.4057 | [-0.2965, 1.1307] |
| width_effect_reference | checks_per_part | 0.0348 | [-0.0601, 0.1335] |
| width_effect_reference | first_proposal_overall_pass | -0.0189 | [-0.0461, 0.0067] |
| width_effect_reference | first_proposal_eq_pass | -0.0228 | [-0.0496, 0.0020] |

## width_effect_dpop

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| width_effect_dpop | checked_vqa | -0.0309 | [-0.0550, -0.0084] |
| width_effect_dpop | checked_siglip | -0.0507 | [-0.0942, -0.0121] |
| width_effect_dpop | checked_dino | -0.0126 | [-0.0231, -0.0031] |
| width_effect_dpop | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| width_effect_dpop | draws | -13.0319 | [-14.5854, -11.5000] |
| width_effect_dpop | placements | -4.2713 | [-6.5000, -2.0053] |
| width_effect_dpop | checks | -1.2766 | [-1.7819, -0.7872] |
| width_effect_dpop | seconds | -0.2684 | [-0.3786, -0.1616] |
| width_effect_dpop | placements_per_part | -0.1400 | [-0.7245, 0.4495] |
| width_effect_dpop | checks_per_part | -0.0456 | [-0.1194, 0.0299] |
| width_effect_dpop | first_proposal_overall_pass | 0.0109 | [-0.0133, 0.0349] |
| width_effect_dpop | first_proposal_eq_pass | 0.0018 | [-0.0204, 0.0226] |

## policy_effect_w4r2

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| policy_effect_w4r2 | checked_vqa | 0.0527 | [0.0164, 0.0914] |
| policy_effect_w4r2 | checked_siglip | 0.0652 | [0.0135, 0.1178] |
| policy_effect_w4r2 | checked_dino | 0.0103 | [-0.0096, 0.0316] |
| policy_effect_w4r2 | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| policy_effect_w4r2 | draws | 1.1489 | [0.0426, 2.2872] |
| policy_effect_w4r2 | placements | -0.8298 | [-3.1118, 1.4043] |
| policy_effect_w4r2 | checks | -0.4628 | [-1.0693, 0.1383] |
| policy_effect_w4r2 | seconds | 0.0955 | [-0.0426, 0.2394] |
| policy_effect_w4r2 | placements_per_part | -0.8160 | [-1.6834, -0.0005] |
| policy_effect_w4r2 | checks_per_part | -0.2843 | [-0.4149, -0.1646] |
| policy_effect_w4r2 | first_proposal_overall_pass | 0.0956 | [0.0522, 0.1400] |
| policy_effect_w4r2 | first_proposal_eq_pass | 0.0859 | [0.0431, 0.1279] |

## policy_effect_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| policy_effect_w4 | checked_vqa | 0.0422 | [0.0111, 0.0747] |
| policy_effect_w4 | checked_siglip | 0.0637 | [0.0027, 0.1242] |
| policy_effect_w4 | checked_dino | 0.0158 | [-0.0048, 0.0378] |
| policy_effect_w4 | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| policy_effect_w4 | draws | 0.5319 | [-1.8298, 2.9149] |
| policy_effect_w4 | placements | -1.0000 | [-3.8830, 1.9097] |
| policy_effect_w4 | checks | -1.0372 | [-1.8085, -0.2872] |
| policy_effect_w4 | seconds | -0.2264 | [-0.6920, 0.0890] |
| policy_effect_w4 | placements_per_part | -0.2703 | [-1.1595, 0.5801] |
| policy_effect_w4 | checks_per_part | -0.2039 | [-0.3273, -0.0908] |
| policy_effect_w4 | first_proposal_overall_pass | 0.0658 | [0.0295, 0.1023] |
| policy_effect_w4 | first_proposal_eq_pass | 0.0613 | [0.0294, 0.0938] |

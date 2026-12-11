# PhysBrick Week 3 · Secondary analyses

Recovered the retrieval summary from cached scores. One linked-memory commit supplied two placements and contributed one donor commit.

Cross-block timing is descriptive.

## Secondary strength and friction replay
| Arm | Setting | PASS | FAIL | UNKNOWN | EMPTY |
|---|---|---:|---:|---:|---:|
| physbrick_w4/base_ref | strength=0.5,friction=0.5 | 174 | 1 | 7 | 6 |
| physbrick_w4/base_ref | strength=1,friction=0.5 | 182 | 0 | 0 | 6 |
| physbrick_w4/base_ref | strength=1.5,friction=0.5 | 177 | 0 | 5 | 6 |
| physbrick_w4/base_ref | strength=1,friction=0.25 | 179 | 0 | 3 | 6 |
| physbrick_w4/base_ref | strength=1,friction=0.75 | 177 | 0 | 5 | 6 |
| physbrick_w4/dpop_mixed_mid | strength=0.5,friction=0.5 | 181 | 1 | 5 | 1 |
| physbrick_w4/dpop_mixed_mid | strength=1,friction=0.5 | 187 | 0 | 0 | 1 |
| physbrick_w4/dpop_mixed_mid | strength=1.5,friction=0.5 | 183 | 0 | 4 | 1 |
| physbrick_w4/dpop_mixed_mid | strength=1,friction=0.25 | 179 | 1 | 7 | 1 |
| physbrick_w4/dpop_mixed_mid | strength=1,friction=0.75 | 179 | 0 | 8 | 1 |
| physbrick_w4r2/base_ref | strength=0.5,friction=0.5 | 181 | 1 | 0 | 6 |
| physbrick_w4r2/base_ref | strength=1,friction=0.5 | 182 | 0 | 0 | 6 |
| physbrick_w4r2/base_ref | strength=1.5,friction=0.5 | 182 | 0 | 0 | 6 |
| physbrick_w4r2/base_ref | strength=1,friction=0.25 | 176 | 0 | 6 | 6 |
| physbrick_w4r2/base_ref | strength=1,friction=0.75 | 180 | 0 | 2 | 6 |
| physbrick_w4r2/dpop_mixed_mid | strength=0.5,friction=0.5 | 183 | 0 | 4 | 1 |
| physbrick_w4r2/dpop_mixed_mid | strength=1,friction=0.5 | 187 | 0 | 0 | 1 |
| physbrick_w4r2/dpop_mixed_mid | strength=1.5,friction=0.5 | 183 | 0 | 4 | 1 |
| physbrick_w4r2/dpop_mixed_mid | strength=1,friction=0.25 | 180 | 0 | 7 | 1 |
| physbrick_w4r2/dpop_mixed_mid | strength=1,friction=0.75 | 179 | 0 | 8 | 1 |
| geom_only_w4/base_ref | strength=0.5,friction=0.5 | 35 | 88 | 65 | 0 |
| geom_only_w4/base_ref | strength=1,friction=0.5 | 36 | 88 | 64 | 0 |
| geom_only_w4/base_ref | strength=1.5,friction=0.5 | 36 | 88 | 64 | 0 |
| geom_only_w4/base_ref | strength=1,friction=0.25 | 37 | 87 | 64 | 0 |
| geom_only_w4/base_ref | strength=1,friction=0.75 | 37 | 86 | 65 | 0 |

[Stage 3.3 recovery summary](recovery-summary.json) · [Receipt hashes](verification.json)

## retrieval_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| retrieval_one_step | 0.9947 | 0.9096 | 6.1117 | 0.4355 | 0.6023 | 0.5110 | 0.6519 | 27.6809 | 32.0532 | 9.3883 | 1.7491 | 5.2446 | 1.5361 |
| retrieval_sequence | 0.9947 | 0.9096 | 6.1223 | 0.4364 | 0.6022 | 0.5109 | 0.6530 | 27.7021 | 31.9309 | 9.3883 | 1.7567 | 5.2155 | 1.5334 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| retrieval_one_step | 187 | 0 | 0 | 1 | 1149 | 0 |
| retrieval_sequence | 187 | 0 | 0 | 1 | 1151 | 0 |

## retrieval_one_step_minus_retrieval_off

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| retrieval_one_step_minus_retrieval_off | draws | 0.1277 | [-0.1277, 0.4894] |
| retrieval_one_step_minus_retrieval_off | placements | 0.1543 | [-0.0106, 0.2979] |
| retrieval_one_step_minus_retrieval_off | checks | 0.0372 | [-0.0426, 0.1436] |
| retrieval_one_step_minus_retrieval_off | seconds | 0.0319 | [0.0098, 0.0572] |
| retrieval_one_step_minus_retrieval_off | model_calls | 2.1649 | [1.7606, 2.5691] |
| retrieval_one_step_minus_retrieval_off | decoder_seconds | 0.0038 | [-0.0147, 0.0254] |
| retrieval_one_step_minus_retrieval_off | geometry_calls | 0.1543 | [-0.0106, 0.2979] |
| retrieval_one_step_minus_retrieval_off | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | empty_start | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | second_piece | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | checked_parts | 0.0266 | [-0.0426, 0.1170] |
| retrieval_one_step_minus_retrieval_off | load_check_seconds | 0.0001 | [-0.0056, 0.0064] |
| retrieval_one_step_minus_retrieval_off | rescue_commits | -0.0160 | [-0.0372, 0.0000] |
| retrieval_one_step_minus_retrieval_off | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | committed_retrieval | 0.0053 | [0.0000, 0.0160] |
| retrieval_one_step_minus_retrieval_off | pool_exhausted_count | -0.0053 | [-0.0160, 0.0000] |
| retrieval_one_step_minus_retrieval_off | eos_rate | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | early_eos_le4_count | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| retrieval_one_step_minus_retrieval_off | draws_per_part | 0.0012 | [-0.0088, 0.0122] |
| retrieval_one_step_minus_retrieval_off | placements_per_part | 0.0024 | [-0.0907, 0.0741] |
| retrieval_one_step_minus_retrieval_off | checks_per_part | -0.0006 | [-0.0128, 0.0086] |
| retrieval_one_step_minus_retrieval_off | raw_siglip | 0.0023 | [-0.0001, 0.0053] |
| retrieval_one_step_minus_retrieval_off | raw_siglip_available | 0.0023 | [-0.0001, 0.0053] |
| retrieval_one_step_minus_retrieval_off | checked_siglip | 0.0023 | [-0.0001, 0.0053] |
| retrieval_one_step_minus_retrieval_off | raw_vqa | -0.0003 | [-0.0027, 0.0022] |
| retrieval_one_step_minus_retrieval_off | raw_vqa_available | -0.0003 | [-0.0027, 0.0022] |
| retrieval_one_step_minus_retrieval_off | checked_vqa | -0.0003 | [-0.0027, 0.0022] |
| retrieval_one_step_minus_retrieval_off | raw_dino | 0.0005 | [-0.0005, 0.0017] |
| retrieval_one_step_minus_retrieval_off | raw_dino_available | 0.0005 | [-0.0005, 0.0018] |
| retrieval_one_step_minus_retrieval_off | checked_dino | 0.0005 | [-0.0005, 0.0017] |
| retrieval_one_step_minus_retrieval_off | first_proposal_geom_pass | 0.0002 | [-0.0031, 0.0044] |
| retrieval_one_step_minus_retrieval_off | first_proposal_eq_pass | 0.0019 | [-0.0009, 0.0054] |
| retrieval_one_step_minus_retrieval_off | first_proposal_overall_pass | 0.0017 | [-0.0022, 0.0071] |

## retrieval_sequence_minus_retrieval_off

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| retrieval_sequence_minus_retrieval_off | draws | 0.1489 | [-0.1064, 0.5106] |
| retrieval_sequence_minus_retrieval_off | placements | 0.0319 | [-0.1330, 0.1649] |
| retrieval_sequence_minus_retrieval_off | checks | 0.0372 | [-0.0319, 0.1383] |
| retrieval_sequence_minus_retrieval_off | seconds | 0.0395 | [0.0181, 0.0655] |
| retrieval_sequence_minus_retrieval_off | model_calls | 2.3457 | [1.8989, 2.7926] |
| retrieval_sequence_minus_retrieval_off | decoder_seconds | 0.0071 | [-0.0116, 0.0301] |
| retrieval_sequence_minus_retrieval_off | geometry_calls | 0.0319 | [-0.1330, 0.1649] |
| retrieval_sequence_minus_retrieval_off | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | empty_start | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | second_piece | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | checked_parts | 0.0372 | [-0.0266, 0.1223] |
| retrieval_sequence_minus_retrieval_off | load_check_seconds | 0.0023 | [-0.0025, 0.0102] |
| retrieval_sequence_minus_retrieval_off | rescue_commits | -0.0213 | [-0.0426, -0.0053] |
| retrieval_sequence_minus_retrieval_off | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | committed_retrieval | 0.0106 | [0.0000, 0.0266] |
| retrieval_sequence_minus_retrieval_off | pool_exhausted_count | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | eos_rate | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | early_eos_le4_count | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| retrieval_sequence_minus_retrieval_off | draws_per_part | -0.0032 | [-0.0158, 0.0092] |
| retrieval_sequence_minus_retrieval_off | placements_per_part | -0.0267 | [-0.1174, 0.0411] |
| retrieval_sequence_minus_retrieval_off | checks_per_part | -0.0033 | [-0.0151, 0.0042] |
| retrieval_sequence_minus_retrieval_off | raw_siglip | 0.0022 | [-0.0002, 0.0052] |
| retrieval_sequence_minus_retrieval_off | raw_siglip_available | 0.0022 | [-0.0002, 0.0052] |
| retrieval_sequence_minus_retrieval_off | checked_siglip | 0.0022 | [-0.0002, 0.0052] |
| retrieval_sequence_minus_retrieval_off | raw_vqa | 0.0005 | [-0.0016, 0.0028] |
| retrieval_sequence_minus_retrieval_off | raw_vqa_available | 0.0005 | [-0.0016, 0.0028] |
| retrieval_sequence_minus_retrieval_off | checked_vqa | 0.0005 | [-0.0016, 0.0028] |
| retrieval_sequence_minus_retrieval_off | raw_dino | 0.0003 | [-0.0006, 0.0015] |
| retrieval_sequence_minus_retrieval_off | raw_dino_available | 0.0003 | [-0.0006, 0.0016] |
| retrieval_sequence_minus_retrieval_off | checked_dino | 0.0003 | [-0.0006, 0.0015] |
| retrieval_sequence_minus_retrieval_off | first_proposal_geom_pass | 0.0012 | [-0.0011, 0.0048] |
| retrieval_sequence_minus_retrieval_off | first_proposal_eq_pass | 0.0023 | [-0.0004, 0.0057] |
| retrieval_sequence_minus_retrieval_off | first_proposal_overall_pass | 0.0028 | [-0.0008, 0.0081] |

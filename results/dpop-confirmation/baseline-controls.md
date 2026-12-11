# PhysBrick Week 3 · Native and inference controls

Recovered from saved endpoints and cached visual scores under the approved parity addendum.

Fixed-root and root-selection arms matched on all 919 distinct shared run-level keys and all 921 shared occurrences per arm. Both logged calls at each repeated key remain in the costs.

Cross-block wall-clock comparisons are descriptive.

[Parity recovery summary](recovery-summary.json) · [Receipt hashes](verification.json)

## native_w1

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.6489 | 0.2181 | 1.3351 | 0.1464 | 0.2387 | 0.3111 | 0.5783 | 2.3245 | 2.3085 | 1.8404 | 0.3931 | 1.7291 | 1.3785 |
| winner_sft_noeos_150 | 0.6968 | 0.3032 | 1.7447 | 0.1605 | 0.2476 | 0.3381 | 0.6444 | 2.7234 | 2.7074 | 2.2606 | 0.4725 | 1.5518 | 1.2957 |
| dpop_collision_mid | 0.7181 | 0.3511 | 1.8883 | 0.1674 | 0.2343 | 0.3389 | 0.6660 | 2.8830 | 2.8351 | 2.4043 | 0.4933 | 1.5014 | 1.2732 |
| dpop_mixed_mid | 0.7500 | 0.3936 | 2.0372 | 0.2039 | 0.2915 | 0.3634 | 0.6852 | 3.0213 | 2.9734 | 2.5000 | 0.5202 | 1.4595 | 1.2272 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 122 | 0 | 0 | 66 | 251 | 0 |
| winner_sft_noeos_150 | 131 | 0 | 0 | 57 | 328 | 0 |
| dpop_collision_mid | 135 | 0 | 0 | 53 | 355 | 0 |
| dpop_mixed_mid | 141 | 0 | 0 | 47 | 383 | 0 |

## native_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.9681 | 0.5319 | 3.5745 | 0.2852 | 0.3962 | 0.4643 | 0.5586 | 17.9787 | 8.5798 | 5.4894 | 1.0794 | 2.4003 | 1.5357 |
| dpop_mixed_mid | 0.9947 | 0.6489 | 4.3032 | 0.3299 | 0.4574 | 0.4820 | 0.6604 | 20.8511 | 8.7394 | 5.8457 | 1.2134 | 2.0309 | 1.3585 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 182 | 0 | 0 | 6 | 672 | 0 |
| dpop_mixed_mid | 187 | 0 | 0 | 1 | 809 | 0 |

## geom_only_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part | raw_vqa | raw_siglip | raw_dino | equilibrium_failure_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.1915 | 0.4149 | 2.3085 | 0.0773 | 0.1263 | 0.1044 | Unavailable | 34.0213 | 25.0798 | 0.0000 | 2.0162 | 10.8641 | 0.0000 | 0.4727 | 0.6092 | 0.5385 | 0.4681 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 36 | 88 | 64 | 0 | 586 | 1260 |

## fixed_root_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_ref | 0.9681 | 0.6436 | 4.4840 | 0.3235 | 0.4414 | 0.4769 | 0.5510 | 21.2553 | 35.9787 | 7.5798 | 1.3372 | 8.0237 | 1.6904 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| base_ref | 182 | 0 | 0 | 6 | 843 | 0 |

## physbrick_w4

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| winner_sft_noeos_150 | 0.9894 | 0.8777 | 6.5532 | 0.4166 | 0.6093 | 0.5157 | 0.6219 | 29.2340 | 33.5000 | 10.4468 | 1.8253 | 5.1120 | 1.5942 |
| dpop_collision_mid | 0.9947 | 0.8298 | 5.7979 | 0.3775 | 0.5473 | 0.4947 | 0.6597 | 26.2553 | 35.0798 | 8.8989 | 1.6013 | 6.0505 | 1.5349 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| winner_sft_noeos_150 | 186 | 0 | 0 | 2 | 1232 | 0 |
| dpop_collision_mid | 187 | 0 | 0 | 1 | 1090 | 0 |

## physbrick_w4r2

| Arm | all_prefix_pass | second_piece | checked_parts | checked_vqa | checked_siglip | checked_dino | first_proposal_overall_pass | draws | placements | checks | seconds | placements_per_part | checks_per_part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dpop_collision_mid | 0.9947 | 0.7819 | 4.6064 | 0.3570 | 0.5199 | 0.4879 | 0.6557 | 13.0213 | 26.5372 | 7.1436 | 1.2226 | 5.7610 | 1.5508 |

| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |
|---|---:|---:|---:|---:|---:|---:|
| dpop_collision_mid | 187 | 0 | 0 | 1 | 866 | 0 |

## native_w1_mixed_minus_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| native_w1_mixed_minus_base_ref | draws | 0.6968 | [0.4149, 0.9894] |
| native_w1_mixed_minus_base_ref | placements | 0.6649 | [0.3936, 0.9468] |
| native_w1_mixed_minus_base_ref | checks | 0.6596 | [0.3723, 0.9681] |
| native_w1_mixed_minus_base_ref | seconds | 0.1271 | [0.0686, 0.1878] |
| native_w1_mixed_minus_base_ref | model_calls | 0.6968 | [0.4149, 0.9894] |
| native_w1_mixed_minus_base_ref | decoder_seconds | 0.1245 | [0.0697, 0.1818] |
| native_w1_mixed_minus_base_ref | geometry_calls | 0.6649 | [0.3936, 0.9468] |
| native_w1_mixed_minus_base_ref | all_prefix_pass | 0.1011 | [0.0585, 0.1436] |
| native_w1_mixed_minus_base_ref | empty_start | -0.1011 | [-0.1436, -0.0585] |
| native_w1_mixed_minus_base_ref | second_piece | 0.1755 | [0.1064, 0.2394] |
| native_w1_mixed_minus_base_ref | checked_parts | 0.7021 | [0.4149, 1.0053] |
| native_w1_mixed_minus_base_ref | load_check_seconds | 0.0032 | [-0.0006, 0.0067] |
| native_w1_mixed_minus_base_ref | rescue_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_base_ref | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_base_ref | pool_exhausted_count | -0.0372 | [-0.0851, 0.0053] |
| native_w1_mixed_minus_base_ref | eos_rate | 0.0319 | [-0.0053, 0.0745] |
| native_w1_mixed_minus_base_ref | early_eos_le4_count | 0.0160 | [-0.0106, 0.0479] |
| native_w1_mixed_minus_base_ref | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_base_ref | draws_per_part | -0.2580 | [-0.4036, -0.1448] |
| native_w1_mixed_minus_base_ref | placements_per_part | -0.2696 | [-0.4177, -0.1519] |
| native_w1_mixed_minus_base_ref | checks_per_part | -0.1513 | [-0.2539, -0.0739] |
| native_w1_mixed_minus_base_ref | raw_siglip | 0.0527 | [0.0117, 0.0936] |
| native_w1_mixed_minus_base_ref | raw_siglip_available | 0.0207 | [-0.0304, 0.0689] |
| native_w1_mixed_minus_base_ref | checked_siglip | 0.0527 | [0.0117, 0.0936] |
| native_w1_mixed_minus_base_ref | raw_vqa | 0.0574 | [0.0307, 0.0859] |
| native_w1_mixed_minus_base_ref | raw_vqa_available | 0.0462 | [0.0122, 0.0818] |
| native_w1_mixed_minus_base_ref | checked_vqa | 0.0574 | [0.0307, 0.0859] |
| native_w1_mixed_minus_base_ref | raw_dino | 0.0523 | [0.0267, 0.0785] |
| native_w1_mixed_minus_base_ref | raw_dino_available | 0.0033 | [-0.0157, 0.0221] |
| native_w1_mixed_minus_base_ref | checked_dino | 0.0523 | [0.0267, 0.0785] |
| native_w1_mixed_minus_base_ref | first_proposal_geom_pass | 0.0436 | [0.0076, 0.0808] |
| native_w1_mixed_minus_base_ref | first_proposal_eq_pass | 0.0895 | [0.0456, 0.1381] |
| native_w1_mixed_minus_base_ref | first_proposal_overall_pass | 0.1068 | [0.0621, 0.1534] |

## native_w1_mixed_minus_winner_sft_noeos_150

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| native_w1_mixed_minus_winner_sft_noeos_150 | draws | 0.2979 | [-0.0266, 0.6170] |
| native_w1_mixed_minus_winner_sft_noeos_150 | placements | 0.2660 | [-0.0585, 0.5798] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checks | 0.2394 | [-0.0798, 0.5479] |
| native_w1_mixed_minus_winner_sft_noeos_150 | seconds | 0.0477 | [-0.0200, 0.1151] |
| native_w1_mixed_minus_winner_sft_noeos_150 | model_calls | 0.2979 | [-0.0266, 0.6170] |
| native_w1_mixed_minus_winner_sft_noeos_150 | decoder_seconds | 0.0462 | [-0.0180, 0.1099] |
| native_w1_mixed_minus_winner_sft_noeos_150 | geometry_calls | 0.2660 | [-0.0585, 0.5798] |
| native_w1_mixed_minus_winner_sft_noeos_150 | all_prefix_pass | 0.0532 | [0.0160, 0.0904] |
| native_w1_mixed_minus_winner_sft_noeos_150 | empty_start | -0.0532 | [-0.0904, -0.0160] |
| native_w1_mixed_minus_winner_sft_noeos_150 | second_piece | 0.0904 | [0.0319, 0.1489] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checked_parts | 0.2926 | [-0.0426, 0.6223] |
| native_w1_mixed_minus_winner_sft_noeos_150 | load_check_seconds | 0.0014 | [-0.0020, 0.0044] |
| native_w1_mixed_minus_winner_sft_noeos_150 | rescue_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_winner_sft_noeos_150 | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_winner_sft_noeos_150 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_winner_sft_noeos_150 | pool_exhausted_count | -0.0266 | [-0.0691, 0.0160] |
| native_w1_mixed_minus_winner_sft_noeos_150 | eos_rate | 0.0319 | [0.0000, 0.0691] |
| native_w1_mixed_minus_winner_sft_noeos_150 | early_eos_le4_count | 0.0213 | [-0.0053, 0.0532] |
| native_w1_mixed_minus_winner_sft_noeos_150 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_winner_sft_noeos_150 | draws_per_part | -0.0779 | [-0.1854, 0.0215] |
| native_w1_mixed_minus_winner_sft_noeos_150 | placements_per_part | -0.0923 | [-0.2001, 0.0090] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checks_per_part | -0.0686 | [-0.1522, 0.0016] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_siglip | 0.0438 | [0.0071, 0.0820] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_siglip_available | 0.0332 | [-0.0113, 0.0778] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checked_siglip | 0.0438 | [0.0071, 0.0820] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_vqa | 0.0433 | [0.0187, 0.0698] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_vqa_available | 0.0414 | [0.0128, 0.0707] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checked_vqa | 0.0433 | [0.0187, 0.0698] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_dino | 0.0253 | [0.0036, 0.0495] |
| native_w1_mixed_minus_winner_sft_noeos_150 | raw_dino_available | -0.0042 | [-0.0183, 0.0100] |
| native_w1_mixed_minus_winner_sft_noeos_150 | checked_dino | 0.0253 | [0.0036, 0.0495] |
| native_w1_mixed_minus_winner_sft_noeos_150 | first_proposal_geom_pass | 0.0058 | [-0.0257, 0.0367] |
| native_w1_mixed_minus_winner_sft_noeos_150 | first_proposal_eq_pass | 0.0431 | [-0.0011, 0.0913] |
| native_w1_mixed_minus_winner_sft_noeos_150 | first_proposal_overall_pass | 0.0408 | [-0.0039, 0.0848] |

## native_w1_mixed_minus_dpop_collision_mid

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| native_w1_mixed_minus_dpop_collision_mid | draws | 0.1383 | [-0.2021, 0.4840] |
| native_w1_mixed_minus_dpop_collision_mid | placements | 0.1383 | [-0.1862, 0.4628] |
| native_w1_mixed_minus_dpop_collision_mid | checks | 0.0957 | [-0.2394, 0.4362] |
| native_w1_mixed_minus_dpop_collision_mid | seconds | 0.0269 | [-0.0373, 0.0917] |
| native_w1_mixed_minus_dpop_collision_mid | model_calls | 0.1383 | [-0.2021, 0.4840] |
| native_w1_mixed_minus_dpop_collision_mid | decoder_seconds | 0.0259 | [-0.0345, 0.0871] |
| native_w1_mixed_minus_dpop_collision_mid | geometry_calls | 0.1383 | [-0.1862, 0.4628] |
| native_w1_mixed_minus_dpop_collision_mid | all_prefix_pass | 0.0319 | [-0.0106, 0.0798] |
| native_w1_mixed_minus_dpop_collision_mid | empty_start | -0.0319 | [-0.0798, 0.0106] |
| native_w1_mixed_minus_dpop_collision_mid | second_piece | 0.0426 | [-0.0160, 0.1011] |
| native_w1_mixed_minus_dpop_collision_mid | checked_parts | 0.1489 | [-0.1969, 0.5000] |
| native_w1_mixed_minus_dpop_collision_mid | load_check_seconds | 0.0009 | [-0.0023, 0.0041] |
| native_w1_mixed_minus_dpop_collision_mid | rescue_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_dpop_collision_mid | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_dpop_collision_mid | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_dpop_collision_mid | pool_exhausted_count | -0.0106 | [-0.0638, 0.0372] |
| native_w1_mixed_minus_dpop_collision_mid | eos_rate | 0.0000 | [-0.0426, 0.0426] |
| native_w1_mixed_minus_dpop_collision_mid | early_eos_le4_count | 0.0213 | [-0.0053, 0.0532] |
| native_w1_mixed_minus_dpop_collision_mid | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| native_w1_mixed_minus_dpop_collision_mid | draws_per_part | -0.0437 | [-0.1395, 0.0516] |
| native_w1_mixed_minus_dpop_collision_mid | placements_per_part | -0.0419 | [-0.1470, 0.0616] |
| native_w1_mixed_minus_dpop_collision_mid | checks_per_part | -0.0461 | [-0.1096, 0.0167] |
| native_w1_mixed_minus_dpop_collision_mid | raw_siglip | 0.0571 | [0.0079, 0.1114] |
| native_w1_mixed_minus_dpop_collision_mid | raw_siglip_available | 0.0623 | [0.0019, 0.1255] |
| native_w1_mixed_minus_dpop_collision_mid | checked_siglip | 0.0571 | [0.0079, 0.1114] |
| native_w1_mixed_minus_dpop_collision_mid | raw_vqa | 0.0364 | [0.0103, 0.0645] |
| native_w1_mixed_minus_dpop_collision_mid | raw_vqa_available | 0.0387 | [0.0098, 0.0694] |
| native_w1_mixed_minus_dpop_collision_mid | checked_vqa | 0.0364 | [0.0103, 0.0645] |
| native_w1_mixed_minus_dpop_collision_mid | raw_dino | 0.0244 | [-0.0013, 0.0521] |
| native_w1_mixed_minus_dpop_collision_mid | raw_dino_available | 0.0116 | [-0.0052, 0.0292] |
| native_w1_mixed_minus_dpop_collision_mid | checked_dino | 0.0244 | [-0.0013, 0.0521] |
| native_w1_mixed_minus_dpop_collision_mid | first_proposal_geom_pass | -0.0072 | [-0.0401, 0.0251] |
| native_w1_mixed_minus_dpop_collision_mid | first_proposal_eq_pass | 0.0295 | [-0.0105, 0.0679] |
| native_w1_mixed_minus_dpop_collision_mid | first_proposal_overall_pass | 0.0191 | [-0.0272, 0.0648] |

## native_w4_mixed_minus_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| native_w4_mixed_minus_base_ref | draws | 2.8723 | [0.6596, 5.0000] |
| native_w4_mixed_minus_base_ref | placements | 0.1596 | [-0.5426, 0.8617] |
| native_w4_mixed_minus_base_ref | checks | 0.3564 | [-0.3617, 1.0426] |
| native_w4_mixed_minus_base_ref | seconds | 0.1341 | [-0.0195, 0.2783] |
| native_w4_mixed_minus_base_ref | model_calls | 0.7181 | [0.1649, 1.2500] |
| native_w4_mixed_minus_base_ref | decoder_seconds | 0.1547 | [0.0222, 0.2822] |
| native_w4_mixed_minus_base_ref | geometry_calls | 0.1596 | [-0.5426, 0.8617] |
| native_w4_mixed_minus_base_ref | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| native_w4_mixed_minus_base_ref | empty_start | -0.0266 | [-0.0532, -0.0053] |
| native_w4_mixed_minus_base_ref | second_piece | 0.1170 | [0.0372, 0.1968] |
| native_w4_mixed_minus_base_ref | checked_parts | 0.7287 | [0.1383, 1.2819] |
| native_w4_mixed_minus_base_ref | load_check_seconds | -0.0188 | [-0.0478, 0.0034] |
| native_w4_mixed_minus_base_ref | rescue_commits | 0.0000 | [0.0000, 0.0000] |
| native_w4_mixed_minus_base_ref | rotated_start_commits | 0.0000 | [0.0000, 0.0000] |
| native_w4_mixed_minus_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| native_w4_mixed_minus_base_ref | pool_exhausted_count | -0.0532 | [-0.1170, 0.0160] |
| native_w4_mixed_minus_base_ref | eos_rate | 0.0426 | [-0.0106, 0.0957] |
| native_w4_mixed_minus_base_ref | early_eos_le4_count | 0.0053 | [-0.0266, 0.0426] |
| native_w4_mixed_minus_base_ref | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| native_w4_mixed_minus_base_ref | draws_per_part | -0.1843 | [-0.3705, -0.0072] |
| native_w4_mixed_minus_base_ref | placements_per_part | -0.3694 | [-0.5815, -0.1720] |
| native_w4_mixed_minus_base_ref | checks_per_part | -0.1772 | [-0.2869, -0.0771] |
| native_w4_mixed_minus_base_ref | raw_siglip | 0.0612 | [-0.0037, 0.1250] |
| native_w4_mixed_minus_base_ref | raw_siglip_available | 0.0506 | [-0.0129, 0.1132] |
| native_w4_mixed_minus_base_ref | checked_siglip | 0.0612 | [-0.0037, 0.1250] |
| native_w4_mixed_minus_base_ref | raw_vqa | 0.0447 | [0.0110, 0.0786] |
| native_w4_mixed_minus_base_ref | raw_vqa_available | 0.0371 | [0.0042, 0.0700] |
| native_w4_mixed_minus_base_ref | checked_vqa | 0.0447 | [0.0110, 0.0786] |
| native_w4_mixed_minus_base_ref | raw_dino | 0.0177 | [-0.0028, 0.0387] |
| native_w4_mixed_minus_base_ref | raw_dino_available | 0.0043 | [-0.0126, 0.0213] |
| native_w4_mixed_minus_base_ref | checked_dino | 0.0177 | [-0.0028, 0.0387] |
| native_w4_mixed_minus_base_ref | first_proposal_geom_pass | 0.0568 | [0.0223, 0.0917] |
| native_w4_mixed_minus_base_ref | first_proposal_eq_pass | 0.0736 | [0.0339, 0.1150] |
| native_w4_mixed_minus_base_ref | first_proposal_overall_pass | 0.1017 | [0.0590, 0.1444] |

## geom_only_w4_base_ref_minus_reference_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| geom_only_w4_base_ref_minus_reference_w4 | draws | 7.0000 | [4.7872, 9.2340] |
| geom_only_w4_base_ref_minus_reference_w4 | placements | -7.8191 | [-10.7023, -4.9255] |
| geom_only_w4_base_ref_minus_reference_w4 | checks | -10.3883 | [-11.1277, -9.6543] |
| geom_only_w4_base_ref_minus_reference_w4 | seconds | 0.0726 | [-0.3926, 0.3763] |
| geom_only_w4_base_ref_minus_reference_w4 | model_calls | 1.7500 | [1.1968, 2.3085] |
| geom_only_w4_base_ref_minus_reference_w4 | decoder_seconds | 0.3949 | [0.2591, 0.5315] |
| geom_only_w4_base_ref_minus_reference_w4 | geometry_calls | -7.8191 | [-10.7023, -4.9255] |
| geom_only_w4_base_ref_minus_reference_w4 | all_prefix_pass | -0.7766 | [-0.8351, -0.7181] |
| geom_only_w4_base_ref_minus_reference_w4 | empty_start | -0.0319 | [-0.0585, -0.0106] |
| geom_only_w4_base_ref_minus_reference_w4 | second_piece | -0.4202 | [-0.4840, -0.3564] |
| geom_only_w4_base_ref_minus_reference_w4 | checked_parts | -3.6596 | [-4.2340, -3.1116] |
| geom_only_w4_base_ref_minus_reference_w4 | load_check_seconds | -0.3092 | [-0.7043, -0.0950] |
| geom_only_w4_base_ref_minus_reference_w4 | rescue_commits | 0.0213 | [-0.0638, 0.1117] |
| geom_only_w4_base_ref_minus_reference_w4 | rotated_start_commits | -0.0904 | [-0.1543, -0.0266] |
| geom_only_w4_base_ref_minus_reference_w4 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| geom_only_w4_base_ref_minus_reference_w4 | pool_exhausted_count | -0.1117 | [-0.1755, -0.0479] |
| geom_only_w4_base_ref_minus_reference_w4 | eos_rate | -0.1862 | [-0.2447, -0.1277] |
| geom_only_w4_base_ref_minus_reference_w4 | early_eos_le4_count | 0.0000 | [-0.0319, 0.0266] |
| geom_only_w4_base_ref_minus_reference_w4 | equilibrium_failure_rate | 0.4681 | [0.3989, 0.5426] |
| geom_only_w4_base_ref_minus_reference_w4 | draws_per_part | 10.2097 | [7.9891, 13.2326] |
| geom_only_w4_base_ref_minus_reference_w4 | placements_per_part | 5.3516 | [3.3582, 8.1678] |
| geom_only_w4_base_ref_minus_reference_w4 | checks_per_part | -1.7406 | [-1.8699, -1.6333] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_siglip | 0.0729 | [0.0200, 0.1265] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_siglip_available | 0.0553 | [0.0048, 0.1077] |
| geom_only_w4_base_ref_minus_reference_w4 | checked_siglip | -0.4099 | [-0.4830, -0.3398] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_vqa | 0.0790 | [0.0441, 0.1158] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_vqa_available | 0.0660 | [0.0327, 0.1012] |
| geom_only_w4_base_ref_minus_reference_w4 | checked_vqa | -0.3164 | [-0.3618, -0.2726] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_dino | 0.0438 | [0.0229, 0.0663] |
| geom_only_w4_base_ref_minus_reference_w4 | raw_dino_available | 0.0281 | [0.0118, 0.0452] |
| geom_only_w4_base_ref_minus_reference_w4 | checked_dino | -0.3903 | [-0.4347, -0.3468] |
| geom_only_w4_base_ref_minus_reference_w4 | first_proposal_geom_pass | -0.0192 | [-0.0494, 0.0100] |

## physbrick_w4_mixed_minus_geom_only_w4_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | draws | -6.4681 | [-8.9362, -4.0213] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | placements | 6.8191 | [3.8617, 9.8617] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checks | 9.3511 | [8.6968, 9.9947] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | seconds | -0.2991 | [-0.4547, -0.1446] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | model_calls | -1.6170 | [-2.2340, -1.0053] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | decoder_seconds | -0.3928 | [-0.5449, -0.2430] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | geometry_calls | 6.8191 | [3.8617, 9.8617] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | all_prefix_pass | 0.8032 | [0.7447, 0.8617] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | empty_start | 0.0053 | [0.0000, 0.0160] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | second_piece | 0.4947 | [0.4255, 0.5638] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checked_parts | 3.7766 | [3.1436, 4.4096] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | load_check_seconds | 0.0844 | [0.0717, 0.0992] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | rescue_commits | 0.0106 | [-0.0851, 0.1064] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | rotated_start_commits | 0.0213 | [-0.0426, 0.0851] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | pool_exhausted_count | 0.0904 | [0.0266, 0.1543] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | eos_rate | 0.2287 | [0.1596, 0.2979] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | early_eos_le4_count | 0.0266 | [-0.0213, 0.0745] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | equilibrium_failure_rate | -0.4681 | [-0.5426, -0.3989] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | draws_per_part | -10.2094 | [-13.2529, -7.9820] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | placements_per_part | -5.6219 | [-8.5850, -3.4556] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checks_per_part | 1.5367 | [1.4408, 1.6491] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_siglip | -0.0092 | [-0.0689, 0.0481] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_siglip_available | -0.0060 | [-0.0650, 0.0512] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checked_siglip | 0.4737 | [0.4014, 0.5481] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_vqa | -0.0368 | [-0.0775, 0.0026] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_vqa_available | -0.0345 | [-0.0744, 0.0042] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checked_vqa | 0.3586 | [0.3173, 0.4007] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_dino | -0.0280 | [-0.0490, -0.0078] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | raw_dino_available | -0.0268 | [-0.0478, -0.0061] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | checked_dino | 0.4061 | [0.3616, 0.4509] |
| physbrick_w4_mixed_minus_geom_only_w4_base_ref | first_proposal_geom_pass | 0.0419 | [0.0088, 0.0747] |

## physbrick_w4r2_mixed_minus_geom_only_w4_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | draws | -19.5000 | [-21.6915, -17.3298] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | placements | 2.5479 | [-0.1330, 5.1703] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checks | 8.0745 | [7.5319, 8.6277] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | seconds | -0.5675 | [-0.7325, -0.4092] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | model_calls | -2.2447 | [-2.8830, -1.6223] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | decoder_seconds | -0.6431 | [-0.8002, -0.4912] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | geometry_calls | 2.5479 | [-0.1330, 5.1703] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | all_prefix_pass | 0.8032 | [0.7447, 0.8617] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | empty_start | 0.0053 | [0.0000, 0.0160] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | second_piece | 0.4255 | [0.3511, 0.5000] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checked_parts | 3.1064 | [2.4681, 3.7340] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | load_check_seconds | 0.0760 | [0.0587, 0.0992] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | rescue_commits | 0.1011 | [0.0000, 0.2074] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | rotated_start_commits | 0.0160 | [-0.0426, 0.0798] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | pool_exhausted_count | 0.4894 | [0.4096, 0.5691] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | eos_rate | 0.1170 | [0.0532, 0.1809] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | early_eos_le4_count | 0.0053 | [-0.0372, 0.0426] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | equilibrium_failure_rate | -0.4681 | [-0.5426, -0.3989] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | draws_per_part | -12.0556 | [-15.1044, -9.8387] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | placements_per_part | -5.7619 | [-8.7220, -3.6162] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checks_per_part | 1.4912 | [1.4007, 1.5987] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_siglip | -0.0599 | [-0.1177, -0.0045] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_siglip_available | -0.0570 | [-0.1144, -0.0023] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checked_siglip | 0.4229 | [0.3486, 0.4992] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_vqa | -0.0677 | [-0.1097, -0.0261] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_vqa_available | -0.0655 | [-0.1069, -0.0248] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checked_vqa | 0.3277 | [0.2815, 0.3753] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_dino | -0.0406 | [-0.0616, -0.0209] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | raw_dino_available | -0.0403 | [-0.0610, -0.0203] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | checked_dino | 0.3935 | [0.3495, 0.4378] |
| physbrick_w4r2_mixed_minus_geom_only_w4_base_ref | first_proposal_geom_pass | 0.0534 | [0.0210, 0.0860] |

## fixed_root_w4_base_ref_minus_reference_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| fixed_root_w4_base_ref_minus_reference_w4 | draws | -5.7660 | [-7.7234, -3.8723] |
| fixed_root_w4_base_ref_minus_reference_w4 | placements | 3.0798 | [1.6330, 4.6065] |
| fixed_root_w4_base_ref_minus_reference_w4 | checks | -2.8085 | [-3.5266, -2.1223] |
| fixed_root_w4_base_ref_minus_reference_w4 | seconds | -0.6064 | [-1.0152, -0.3413] |
| fixed_root_w4_base_ref_minus_reference_w4 | model_calls | -1.4415 | [-1.9309, -0.9681] |
| fixed_root_w4_base_ref_minus_reference_w4 | decoder_seconds | -0.3738 | [-0.4924, -0.2593] |
| fixed_root_w4_base_ref_minus_reference_w4 | geometry_calls | 3.0798 | [1.6330, 4.6065] |
| fixed_root_w4_base_ref_minus_reference_w4 | all_prefix_pass | 0.0000 | [0.0000, 0.0000] |
| fixed_root_w4_base_ref_minus_reference_w4 | empty_start | 0.0000 | [0.0000, 0.0000] |
| fixed_root_w4_base_ref_minus_reference_w4 | second_piece | -0.1915 | [-0.2500, -0.1330] |
| fixed_root_w4_base_ref_minus_reference_w4 | checked_parts | -1.4840 | [-1.9947, -0.9947] |
| fixed_root_w4_base_ref_minus_reference_w4 | load_check_seconds | -0.2248 | [-0.5953, -0.0250] |
| fixed_root_w4_base_ref_minus_reference_w4 | rescue_commits | 0.0479 | [-0.0053, 0.1011] |
| fixed_root_w4_base_ref_minus_reference_w4 | rotated_start_commits | -0.2819 | [-0.3457, -0.2181] |
| fixed_root_w4_base_ref_minus_reference_w4 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| fixed_root_w4_base_ref_minus_reference_w4 | pool_exhausted_count | 0.1064 | [0.0585, 0.1543] |
| fixed_root_w4_base_ref_minus_reference_w4 | eos_rate | -0.1170 | [-0.1702, -0.0638] |
| fixed_root_w4_base_ref_minus_reference_w4 | early_eos_le4_count | -0.0106 | [-0.0266, 0.0000] |
| fixed_root_w4_base_ref_minus_reference_w4 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| fixed_root_w4_base_ref_minus_reference_w4 | draws_per_part | 0.2126 | [0.1254, 0.3112] |
| fixed_root_w4_base_ref_minus_reference_w4 | placements_per_part | 2.5112 | [1.6460, 3.5361] |
| fixed_root_w4_base_ref_minus_reference_w4 | checks_per_part | -0.0503 | [-0.1213, 0.0234] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_siglip | -0.0949 | [-0.1329, -0.0592] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_siglip_available | -0.0980 | [-0.1367, -0.0611] |
| fixed_root_w4_base_ref_minus_reference_w4 | checked_siglip | -0.0949 | [-0.1329, -0.0592] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_vqa | -0.0702 | [-0.0966, -0.0458] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_vqa_available | -0.0725 | [-0.0995, -0.0475] |
| fixed_root_w4_base_ref_minus_reference_w4 | checked_vqa | -0.0702 | [-0.0966, -0.0458] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_dino | -0.0178 | [-0.0295, -0.0065] |
| fixed_root_w4_base_ref_minus_reference_w4 | raw_dino_available | -0.0197 | [-0.0324, -0.0073] |
| fixed_root_w4_base_ref_minus_reference_w4 | checked_dino | -0.0178 | [-0.0295, -0.0065] |
| fixed_root_w4_base_ref_minus_reference_w4 | first_proposal_geom_pass | -0.0199 | [-0.0402, -0.0009] |
| fixed_root_w4_base_ref_minus_reference_w4 | first_proposal_eq_pass | -0.0244 | [-0.0443, -0.0063] |
| fixed_root_w4_base_ref_minus_reference_w4 | first_proposal_overall_pass | -0.0334 | [-0.0576, -0.0115] |

## physbrick_w4_mixed_minus_fixed_root_w4_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | draws | 6.2979 | [3.8080, 8.8085] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | placements | -4.0798 | [-6.9149, -1.2552] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checks | 1.7713 | [0.8617, 2.6277] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | seconds | 0.3800 | [0.2105, 0.5487] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | model_calls | 1.5745 | [0.9520, 2.2021] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | decoder_seconds | 0.3758 | [0.2253, 0.5269] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | geometry_calls | -4.0798 | [-6.9149, -1.2552] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | empty_start | -0.0266 | [-0.0532, -0.0053] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | second_piece | 0.2660 | [0.1915, 0.3351] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checked_parts | 1.6011 | [0.9309, 2.2819] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | load_check_seconds | 0.0000 | [-0.0308, 0.0244] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | rescue_commits | -0.0160 | [-0.1117, 0.0745] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | rotated_start_commits | 0.2128 | [0.1543, 0.2766] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | pool_exhausted_count | -0.1277 | [-0.2074, -0.0532] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | eos_rate | 0.1596 | [0.0851, 0.2394] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | early_eos_le4_count | 0.0372 | [0.0000, 0.0798] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | draws_per_part | -0.2122 | [-0.3603, -0.0760] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | placements_per_part | -2.7816 | [-4.0782, -1.6156] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checks_per_part | -0.1537 | [-0.2860, -0.0311] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_siglip | 0.1586 | [0.0929, 0.2241] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_siglip_available | 0.1473 | [0.0829, 0.2119] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checked_siglip | 0.1586 | [0.0929, 0.2241] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_vqa | 0.1123 | [0.0790, 0.1467] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_vqa_available | 0.1040 | [0.0716, 0.1370] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checked_vqa | 0.1123 | [0.0790, 0.1467] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_dino | 0.0336 | [0.0123, 0.0558] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | raw_dino_available | 0.0211 | [0.0018, 0.0395] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | checked_dino | 0.0336 | [0.0123, 0.0558] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | first_proposal_geom_pass | 0.0427 | [0.0086, 0.0766] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | first_proposal_eq_pass | 0.0857 | [0.0483, 0.1254] |
| physbrick_w4_mixed_minus_fixed_root_w4_base_ref | first_proposal_overall_pass | 0.0993 | [0.0602, 0.1397] |

## physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | draws | -6.7340 | [-8.7556, -4.7447] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | placements | -8.3511 | [-10.9947, -5.7286] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checks | 0.4947 | [-0.3245, 1.2979] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | seconds | 0.1116 | [-0.0566, 0.2736] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | model_calls | 0.9468 | [0.3190, 1.5691] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | decoder_seconds | 0.1256 | [-0.0199, 0.2674] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | geometry_calls | -8.3511 | [-10.9947, -5.7286] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | empty_start | -0.0266 | [-0.0532, -0.0053] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | second_piece | 0.1968 | [0.1117, 0.2766] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checked_parts | 0.9309 | [0.2553, 1.6011] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | load_check_seconds | -0.0084 | [-0.0412, 0.0194] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | rescue_commits | 0.0745 | [-0.0319, 0.1809] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | rotated_start_commits | 0.2074 | [0.1489, 0.2660] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | pool_exhausted_count | 0.2713 | [0.1702, 0.3670] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | eos_rate | 0.0479 | [-0.0266, 0.1223] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | early_eos_le4_count | 0.0160 | [-0.0160, 0.0479] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | draws_per_part | -2.0585 | [-2.2011, -1.9285] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | placements_per_part | -2.9216 | [-4.1831, -1.7555] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checks_per_part | -0.1992 | [-0.3213, -0.0812] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_siglip | 0.1079 | [0.0379, 0.1786] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_siglip_available | 0.0963 | [0.0276, 0.1654] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checked_siglip | 0.1079 | [0.0379, 0.1786] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_vqa | 0.0814 | [0.0440, 0.1208] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_vqa_available | 0.0729 | [0.0365, 0.1109] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checked_vqa | 0.0814 | [0.0440, 0.1208] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_dino | 0.0210 | [-0.0011, 0.0435] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | raw_dino_available | 0.0075 | [-0.0116, 0.0268] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | checked_dino | 0.0210 | [-0.0011, 0.0435] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | first_proposal_geom_pass | 0.0541 | [0.0206, 0.0871] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | first_proposal_eq_pass | 0.0875 | [0.0499, 0.1275] |
| physbrick_w4r2_mixed_minus_fixed_root_w4_base_ref | first_proposal_overall_pass | 0.1101 | [0.0690, 0.1522] |

## physbrick_w4_winner_sft_noeos_150_minus_reference_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | draws | 2.2128 | [0.0851, 4.3830] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | placements | 0.6011 | [-2.1755, 3.3140] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checks | 0.0585 | [-0.7394, 0.8564] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | seconds | -0.1183 | [-0.5837, 0.1847] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | model_calls | 0.5532 | [0.0213, 1.0957] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | decoder_seconds | 0.0976 | [-0.0321, 0.2297] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | geometry_calls | 0.6011 | [-2.1755, 3.3140] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | all_prefix_pass | 0.0213 | [0.0053, 0.0426] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | empty_start | -0.0213 | [-0.0426, -0.0053] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | second_piece | 0.0426 | [0.0000, 0.0904] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checked_parts | 0.5851 | [0.0053, 1.1809] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | load_check_seconds | -0.2127 | [-0.6056, -0.0003] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | rescue_commits | 0.0798 | [-0.0161, 0.1755] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | rotated_start_commits | -0.0532 | [-0.1064, 0.0000] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | pool_exhausted_count | -0.0372 | [-0.0957, 0.0213] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | eos_rate | -0.0372 | [-0.1064, 0.0319] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | early_eos_le4_count | -0.0053 | [-0.0426, 0.0319] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | draws_per_part | -0.0666 | [-0.1553, 0.0208] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | placements_per_part | -0.4005 | [-1.1870, 0.3455] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checks_per_part | -0.1465 | [-0.2597, -0.0372] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_siglip | 0.0731 | [0.0252, 0.1235] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_siglip_available | 0.0619 | [0.0174, 0.1074] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checked_siglip | 0.0731 | [0.0252, 0.1235] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_vqa | 0.0229 | [-0.0063, 0.0530] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_vqa_available | 0.0144 | [-0.0131, 0.0421] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checked_vqa | 0.0229 | [-0.0063, 0.0530] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_dino | 0.0210 | [0.0007, 0.0423] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | raw_dino_available | 0.0101 | [-0.0070, 0.0264] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | checked_dino | 0.0210 | [0.0007, 0.0423] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | first_proposal_geom_pass | 0.0165 | [-0.0138, 0.0472] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | first_proposal_eq_pass | 0.0317 | [0.0021, 0.0636] |
| physbrick_w4_winner_sft_noeos_150_minus_reference_w4 | first_proposal_overall_pass | 0.0375 | [0.0033, 0.0742] |

## physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | draws | -1.6809 | [-3.8936, 0.5745] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | placements | -1.6011 | [-4.2553, 1.1011] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checks | -1.0957 | [-1.8406, -0.3297] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | seconds | -0.1081 | [-0.2559, 0.0372] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | model_calls | -0.4202 | [-0.9734, 0.1436] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | decoder_seconds | -0.0955 | [-0.2307, 0.0391] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | geometry_calls | -1.6011 | [-4.2553, 1.1011] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | all_prefix_pass | 0.0053 | [0.0000, 0.0160] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | empty_start | -0.0053 | [-0.0160, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | second_piece | 0.0319 | [-0.0106, 0.0745] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_parts | -0.4681 | [-1.0745, 0.1543] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | load_check_seconds | -0.0121 | [-0.0301, 0.0061] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | rescue_commits | -0.0479 | [-0.1330, 0.0426] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | rotated_start_commits | -0.0160 | [-0.0585, 0.0266] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | pool_exhausted_count | 0.0160 | [-0.0426, 0.0745] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | eos_rate | 0.0798 | [0.0000, 0.1543] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | early_eos_le4_count | 0.0319 | [-0.0106, 0.0746] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | draws_per_part | 0.0669 | [-0.0291, 0.1635] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | placements_per_part | 0.1301 | [-0.6426, 0.9045] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checks_per_part | -0.0574 | [-0.1716, 0.0501] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_siglip | -0.0093 | [-0.0551, 0.0371] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_siglip_available | -0.0127 | [-0.0577, 0.0330] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_siglip | -0.0093 | [-0.0551, 0.0371] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_vqa | 0.0192 | [-0.0061, 0.0462] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_vqa_available | 0.0171 | [-0.0079, 0.0434] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_vqa | 0.0192 | [-0.0061, 0.0462] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_dino | -0.0051 | [-0.0192, 0.0098] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_dino_available | -0.0087 | [-0.0231, 0.0064] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_dino | -0.0051 | [-0.0192, 0.0098] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_geom_pass | 0.0062 | [-0.0233, 0.0355] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_eq_pass | 0.0296 | [-0.0039, 0.0635] |
| physbrick_w4_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_overall_pass | 0.0283 | [-0.0092, 0.0651] |

## physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | draws | -14.7128 | [-16.7875, -12.5957] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | placements | -5.8723 | [-8.4255, -3.3138] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checks | -2.3723 | [-3.0745, -1.6596] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | seconds | -0.3765 | [-0.5356, -0.2130] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | model_calls | -1.0479 | [-1.6543, -0.4149] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | decoder_seconds | -0.3458 | [-0.4901, -0.1966] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | geometry_calls | -5.8723 | [-8.4255, -3.3138] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | all_prefix_pass | 0.0053 | [0.0000, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | empty_start | -0.0053 | [-0.0160, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | second_piece | -0.0372 | [-0.0904, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_parts | -1.1383 | [-1.7979, -0.4521] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | load_check_seconds | -0.0205 | [-0.0415, 0.0031] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | rescue_commits | 0.0426 | [-0.0585, 0.1489] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | rotated_start_commits | -0.0213 | [-0.0691, 0.0266] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | pool_exhausted_count | 0.4149 | [0.3245, 0.5000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | eos_rate | -0.0319 | [-0.1011, 0.0372] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | early_eos_le4_count | 0.0106 | [-0.0266, 0.0479] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | draws_per_part | -1.7793 | [-1.8773, -1.6803] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | placements_per_part | -0.0099 | [-0.8615, 0.7861] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checks_per_part | -0.1030 | [-0.2195, 0.0060] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_siglip | -0.0601 | [-0.1079, -0.0124] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_siglip_available | -0.0637 | [-0.1109, -0.0171] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_siglip | -0.0601 | [-0.1079, -0.0124] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_vqa | -0.0117 | [-0.0411, 0.0181] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_vqa_available | -0.0140 | [-0.0435, 0.0158] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_vqa | -0.0117 | [-0.0411, 0.0181] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_dino | -0.0177 | [-0.0327, -0.0023] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | raw_dino_available | -0.0222 | [-0.0376, -0.0069] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | checked_dino | -0.0177 | [-0.0327, -0.0023] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_geom_pass | 0.0177 | [-0.0109, 0.0457] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_eq_pass | 0.0314 | [-0.0068, 0.0684] |
| physbrick_w4r2_mixed_minus_physbrick_w4_winner_sft_noeos_150 | first_proposal_overall_pass | 0.0392 | [-0.0000, 0.0776] |

## physbrick_w4_dpop_collision_mid_minus_reference_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | draws | -0.7660 | [-3.1277, 1.6596] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | placements | 2.1809 | [-0.7343, 5.0852] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checks | -1.4894 | [-2.3298, -0.6649] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | seconds | -0.3423 | [-0.8107, -0.0322] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | model_calls | -0.1915 | [-0.7819, 0.4149] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | decoder_seconds | -0.1095 | [-0.2512, 0.0334] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | geometry_calls | 2.1809 | [-0.7343, 5.0852] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | empty_start | -0.0266 | [-0.0532, -0.0053] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | second_piece | -0.0053 | [-0.0585, 0.0532] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checked_parts | -0.1702 | [-0.7979, 0.4787] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | load_check_seconds | -0.2264 | [-0.6216, -0.0147] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | rescue_commits | 0.0106 | [-0.0957, 0.1170] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | rotated_start_commits | -0.0585 | [-0.1170, 0.0000] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | pool_exhausted_count | 0.0426 | [-0.0266, 0.1117] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | eos_rate | -0.0851 | [-0.1596, -0.0053] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | early_eos_le4_count | -0.0160 | [-0.0532, 0.0160] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | draws_per_part | 0.0008 | [-0.0980, 0.0967] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | placements_per_part | 0.5380 | [-0.4096, 1.4583] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checks_per_part | -0.2058 | [-0.3283, -0.0917] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_siglip | 0.0111 | [-0.0508, 0.0746] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_siglip_available | -0.0037 | [-0.0637, 0.0574] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checked_siglip | 0.0111 | [-0.0508, 0.0746] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_vqa | -0.0161 | [-0.0555, 0.0247] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_vqa_available | -0.0271 | [-0.0642, 0.0106] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checked_vqa | -0.0161 | [-0.0555, 0.0247] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_dino | -0.0000 | [-0.0218, 0.0226] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | raw_dino_available | -0.0157 | [-0.0332, 0.0016] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | checked_dino | -0.0000 | [-0.0218, 0.0226] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | first_proposal_geom_pass | 0.0182 | [-0.0191, 0.0548] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | first_proposal_eq_pass | 0.0781 | [0.0460, 0.1113] |
| physbrick_w4_dpop_collision_mid_minus_reference_w4 | first_proposal_overall_pass | 0.0753 | [0.0359, 0.1169] |

## physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | draws | 1.2979 | [-1.0000, 3.5106] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | placements | -3.1809 | [-6.0319, -0.3457] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checks | 0.4521 | [-0.3032, 1.2021] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | seconds | 0.1159 | [-0.0312, 0.2585] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | model_calls | 0.3245 | [-0.2500, 0.8777] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | decoder_seconds | 0.1116 | [-0.0234, 0.2420] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | geometry_calls | -3.1809 | [-6.0319, -0.3457] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | all_prefix_pass | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | empty_start | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | second_piece | 0.0798 | [0.0319, 0.1330] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checked_parts | 0.2872 | [-0.3404, 0.8936] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | load_check_seconds | 0.0016 | [-0.0151, 0.0187] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | rescue_commits | 0.0213 | [-0.0745, 0.1117] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | rotated_start_commits | -0.0106 | [-0.0585, 0.0319] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | pool_exhausted_count | -0.0638 | [-0.1383, 0.0106] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | eos_rate | 0.1277 | [0.0479, 0.2074] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | early_eos_le4_count | 0.0426 | [0.0053, 0.0851] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | draws_per_part | -0.0005 | [-0.0973, 0.1014] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | placements_per_part | -0.8083 | [-1.6553, 0.0678] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checks_per_part | 0.0019 | [-0.1072, 0.1079] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_siglip | 0.0527 | [-0.0001, 0.1070] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_siglip_available | 0.0529 | [0.0014, 0.1057] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checked_siglip | 0.0527 | [-0.0001, 0.1070] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_vqa | 0.0583 | [0.0261, 0.0913] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_vqa_available | 0.0586 | [0.0272, 0.0905] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checked_vqa | 0.0583 | [0.0261, 0.0913] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_dino | 0.0159 | [0.0001, 0.0328] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | raw_dino_available | 0.0170 | [0.0021, 0.0322] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | checked_dino | 0.0159 | [0.0001, 0.0328] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_geom_pass | 0.0046 | [-0.0295, 0.0380] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_eq_pass | -0.0168 | [-0.0451, 0.0120] |
| physbrick_w4_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_overall_pass | -0.0095 | [-0.0468, 0.0276] |

## physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | draws | -11.7340 | [-13.8191, -9.7128] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | placements | -7.4521 | [-9.8883, -5.0105] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checks | -0.8245 | [-1.5851, -0.0691] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | seconds | -0.1525 | [-0.3133, 0.0032] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | model_calls | -0.3032 | [-0.9521, 0.3245] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | decoder_seconds | -0.1387 | [-0.2860, 0.0027] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | geometry_calls | -7.4521 | [-9.8883, -5.0105] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | all_prefix_pass | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | empty_start | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | second_piece | 0.0106 | [-0.0532, 0.0691] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checked_parts | -0.3830 | [-1.0904, 0.2979] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | load_check_seconds | -0.0068 | [-0.0261, 0.0149] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | rescue_commits | 0.1117 | [0.0053, 0.2181] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | rotated_start_commits | -0.0160 | [-0.0585, 0.0266] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | pool_exhausted_count | 0.3351 | [0.2394, 0.4309] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | eos_rate | 0.0160 | [-0.0532, 0.0904] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | early_eos_le4_count | 0.0213 | [-0.0106, 0.0585] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | draws_per_part | -1.8467 | [-1.9531, -1.7322] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | placements_per_part | -0.9483 | [-1.8654, -0.0346] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checks_per_part | -0.0437 | [-0.1494, 0.0636] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_siglip | 0.0019 | [-0.0542, 0.0575] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_siglip_available | 0.0019 | [-0.0527, 0.0566] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checked_siglip | 0.0019 | [-0.0542, 0.0575] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_vqa | 0.0274 | [-0.0073, 0.0627] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_vqa_available | 0.0276 | [-0.0060, 0.0615] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checked_vqa | 0.0274 | [-0.0073, 0.0627] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_dino | 0.0032 | [-0.0142, 0.0211] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | raw_dino_available | 0.0035 | [-0.0138, 0.0209] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | checked_dino | 0.0032 | [-0.0142, 0.0211] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_geom_pass | 0.0160 | [-0.0160, 0.0480] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_eq_pass | -0.0149 | [-0.0463, 0.0165] |
| physbrick_w4r2_mixed_minus_physbrick_w4_dpop_collision_mid | first_proposal_overall_pass | 0.0014 | [-0.0340, 0.0374] |

## physbrick_w4r2_dpop_collision_mid_minus_reference_w4

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | draws | -14.0000 | [-16.0957, -11.9468] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | placements | -6.3617 | [-9.0959, -3.6064] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checks | -3.2447 | [-3.9840, -2.5160] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | seconds | -0.7210 | [-1.1855, -0.4151] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | model_calls | -1.2447 | [-1.8032, -0.6914] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | decoder_seconds | -0.4511 | [-0.5818, -0.3225] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | geometry_calls | -6.3617 | [-9.0959, -3.6064] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | all_prefix_pass | 0.0266 | [0.0053, 0.0532] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | empty_start | -0.0266 | [-0.0532, -0.0053] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | second_piece | -0.0532 | [-0.1117, 0.0053] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checked_parts | -1.3617 | [-1.9468, -0.7819] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | load_check_seconds | -0.2513 | [-0.6477, -0.0365] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | rescue_commits | 0.0000 | [-0.1117, 0.1117] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | rotated_start_commits | -0.0745 | [-0.1330, -0.0160] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | pool_exhausted_count | 0.4840 | [0.4043, 0.5638] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | eos_rate | -0.0904 | [-0.1702, -0.0106] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | early_eos_le4_count | -0.0160 | [-0.0532, 0.0160] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | draws_per_part | -1.7008 | [-1.7988, -1.6012] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | placements_per_part | 0.2485 | [-0.6557, 1.1318] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checks_per_part | -0.1898 | [-0.3079, -0.0752] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_siglip | -0.0164 | [-0.0737, 0.0412] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_siglip_available | -0.0313 | [-0.0865, 0.0241] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checked_siglip | -0.0164 | [-0.0737, 0.0412] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_vqa | -0.0366 | [-0.0717, -0.0003] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_vqa_available | -0.0477 | [-0.0810, -0.0135] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checked_vqa | -0.0366 | [-0.0717, -0.0003] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_dino | -0.0068 | [-0.0294, 0.0162] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | raw_dino_available | -0.0230 | [-0.0419, -0.0045] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | checked_dino | -0.0068 | [-0.0294, 0.0162] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | first_proposal_geom_pass | 0.0353 | [0.0003, 0.0706] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | first_proposal_eq_pass | 0.0553 | [0.0200, 0.0907] |
| physbrick_w4r2_dpop_collision_mid_minus_reference_w4 | first_proposal_overall_pass | 0.0713 | [0.0311, 0.1128] |

## physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | draws | 14.5319 | [12.6383, 16.4255] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | placements | 5.3617 | [2.6489, 8.0745] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checks | 2.2074 | [1.5106, 2.9043] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | seconds | 0.4945 | [0.3626, 0.6268] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | model_calls | 1.3777 | [0.8457, 1.9043] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | decoder_seconds | 0.4532 | [0.3306, 0.5758] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | geometry_calls | 5.3617 | [2.6489, 8.0745] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | all_prefix_pass | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | empty_start | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | second_piece | 0.1277 | [0.0691, 0.1915] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_parts | 1.4787 | [0.9096, 2.0426] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | load_check_seconds | 0.0265 | [0.0136, 0.0396] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | rescue_commits | 0.0319 | [-0.0745, 0.1330] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | rotated_start_commits | 0.0053 | [-0.0372, 0.0479] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | pool_exhausted_count | -0.5053 | [-0.5798, -0.4309] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | eos_rate | 0.1330 | [0.0479, 0.2181] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | early_eos_le4_count | 0.0426 | [0.0000, 0.0904] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | draws_per_part | 1.7012 | [1.5965, 1.8014] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | placements_per_part | -0.5188 | [-1.2842, 0.2966] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checks_per_part | -0.0141 | [-0.1288, 0.0962] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_siglip | 0.0801 | [0.0272, 0.1337] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_siglip_available | 0.0806 | [0.0289, 0.1332] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_siglip | 0.0801 | [0.0272, 0.1337] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_vqa | 0.0788 | [0.0485, 0.1099] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_vqa_available | 0.0792 | [0.0491, 0.1102] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_vqa | 0.0788 | [0.0485, 0.1099] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_dino | 0.0226 | [0.0059, 0.0403] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_dino_available | 0.0243 | [0.0086, 0.0409] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_dino | 0.0226 | [0.0059, 0.0403] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_geom_pass | -0.0126 | [-0.0454, 0.0200] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_eq_pass | 0.0060 | [-0.0233, 0.0364] |
| physbrick_w4_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_overall_pass | -0.0055 | [-0.0414, 0.0311] |

## physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid

| Treatment minus control | Metric | Difference | 95% interval |
|---|---|---:|---:|
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | draws | 1.5000 | [0.4255, 2.5638] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | placements | 1.0904 | [-0.8564, 2.9415] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checks | 0.9309 | [0.2979, 1.5745] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | seconds | 0.2262 | [0.0984, 0.3506] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | model_calls | 0.7500 | [0.2128, 1.2819] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | decoder_seconds | 0.2029 | [0.0858, 0.3180] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | geometry_calls | 1.0904 | [-0.8564, 2.9415] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | all_prefix_pass | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | empty_start | 0.0000 | [-0.0160, 0.0160] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | second_piece | 0.0585 | [0.0000, 0.1170] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_parts | 0.8085 | [0.2287, 1.3778] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | load_check_seconds | 0.0181 | [0.0040, 0.0345] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | rescue_commits | 0.1223 | [0.0160, 0.2287] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | rotated_start_commits | 0.0000 | [-0.0426, 0.0426] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | committed_retrieval | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | pool_exhausted_count | -0.1064 | [-0.1968, -0.0106] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | eos_rate | 0.0213 | [-0.0479, 0.0957] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | early_eos_le4_count | 0.0213 | [-0.0106, 0.0585] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | equilibrium_failure_rate | 0.0000 | [0.0000, 0.0000] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | draws_per_part | -0.1451 | [-0.2511, -0.0395] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | placements_per_part | -0.6588 | [-1.4065, 0.1080] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checks_per_part | -0.0596 | [-0.1582, 0.0354] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_siglip | 0.0294 | [-0.0243, 0.0817] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_siglip_available | 0.0296 | [-0.0230, 0.0807] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_siglip | 0.0294 | [-0.0243, 0.0817] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_vqa | 0.0479 | [0.0138, 0.0826] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_vqa_available | 0.0482 | [0.0147, 0.0822] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_vqa | 0.0479 | [0.0138, 0.0826] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_dino | 0.0100 | [-0.0069, 0.0273] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | raw_dino_available | 0.0108 | [-0.0057, 0.0278] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | checked_dino | 0.0100 | [-0.0069, 0.0273] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_geom_pass | -0.0011 | [-0.0326, 0.0312] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_eq_pass | 0.0079 | [-0.0223, 0.0386] |
| physbrick_w4r2_mixed_minus_physbrick_w4r2_dpop_collision_mid | first_proposal_overall_pass | 0.0054 | [-0.0300, 0.0424] |

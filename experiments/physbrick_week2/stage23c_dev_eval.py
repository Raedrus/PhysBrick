"""Run the frozen single-model and reduced-width comparison on exposed DEV."""

import argparse

from checked_io import save
from stage22b_common import arm_summaries, checked_adapter
from stage22b_train import verify_inputs
from stage23_eval import interval_table, paired, table
from stage23b_eval import decomposition, timing
from stage23b_screen import collect, release, run_block
from stage23c_reserve import (BASELINE, COLLISION, COSTS, EVAL, MIXED, REDUCED, RESERVE, WIDE,
                             WIDTH_METRICS, mean, single_models)
from week2 import DEV, fingerprint, read

WINNER_SFT = "winner_sft_noeos_150"


def decide(arms, best, reduced):
    stability = {r: mean(rows[best], "all_prefix_pass") >= mean(rows[BASELINE], "all_prefix_pass") - .02
                 and rows[best]["offline_replay_failure"]["numerator"] == 0 for r, rows in arms.items()}
    ref, wide, narrow, ref_narrow = (arms[WIDE][BASELINE], arms[WIDE][best],
                                    arms[reduced][best], arms[reduced][BASELINE])
    floor = mean(ref, "checked_vqa") - .01
    route_a = dict(vqa_floor=mean(narrow, "checked_vqa") >= floor,
                   vqa_vs_reference_same_width=mean(narrow, "checked_vqa") > mean(ref_narrow, "checked_vqa"),
                   **{key: mean(narrow, key) < mean(ref, key) for key in COSTS})
    route_b = dict(vqa_vs_reference=mean(wide, "checked_vqa") > mean(ref, "checked_vqa"),
                   vqa_vs_winner_sft=mean(wide, "checked_vqa") > mean(arms[WIDE][WINNER_SFT], "checked_vqa"),
                   **{key: (mean(wide, key) is not None and mean(ref, key) is not None
                            and mean(wide, key) < mean(ref, key)) for key in ("placements_per_part", "checks_per_part")})
    a, b = all(route_a.values()), all(route_b.values())
    ref_meets_floor = mean(ref_narrow, "checked_vqa") >= floor
    return dict(gate=all(stability.values()) and (a or b), stability=stability, stability_gate=all(stability.values()),
                route_a=a, route_b=b, route_a_checks=route_a, route_b_checks=route_b, vqa_floor=floor,
                reference_reduced_meets_floor=ref_meets_floor,
                width_saving_available_to_reference=ref_meets_floor and all(
                    mean(ref_narrow, key) <= mean(narrow, key) for key in COSTS),
                reference_reduced_costs_below_reference_wide=all(
                    mean(ref_narrow, key) < mean(ref, key) for key in COSTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from test_stage23c import require_tests
    require_tests()
    if EVAL.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing DEV run")
    if (EVAL / "eval_decision.json").exists():
        return
    decision_file = RESERVE / "reserve_decision.json"
    frozen = read(decision_file)
    assert frozen["advance_to_dev"], "No single-model candidate qualified on reserve"
    assert frozen["results_sha256"] == fingerprint(RESERVE / "results.json")
    assert frozen["cohort_sha256"] == fingerprint(RESERVE / "reserve_cohort.json")
    best, reduced = frozen["best_single"], frozen["reduced_width"]
    assert reduced in REDUCED
    reference, input_hashes = verify_inputs()
    singles = single_models()
    assert frozen["adapter_sha256"] == {name: cfg[1] for name, cfg in singles.items()}
    comparator = MIXED if best == COLLISION else COLLISION
    policies = {BASELINE: (None, None), WINNER_SFT: checked_adapter("winner_sft_noeos", 150),
                comparator: singles[comparator], best: singles[best]}
    assert len(policies) == 4
    deck = {name: list(policies) for name in ("native_w1", "native_w4", reduced, WIDE)}
    registration = dict(input_sha256=input_hashes, reserve_decision_sha256=fingerprint(decision_file),
                        best_single=best, reduced_width=reduced, reduced_width_qualified=frozen["reduced_width_qualified"],
                        policies={name: cfg[1] for name, cfg in policies.items()}, regimes=deck)
    registration_path = EVAL / "registration.json"
    if registration_path.exists():
        assert read(registration_path) == registration
    else:
        save(registration_path, registration)
    models = {}
    run_block(EVAL, DEV, reference, deck, policies, models)
    release(models)
    groups = {r: collect(EVAL / r, policies) for r in deck}
    arms = {r: arm_summaries(group) for r, group in groups.items()}
    paired_regimes = {r: {f"{best} minus {arm}": paired(group[best], group[arm])
                          for arm in policies if arm != best} for r, group in groups.items()}
    direct = {"width effect on reference": paired(groups[reduced][BASELINE], groups[WIDE][BASELINE]),
              "width effect on selected DPOP": paired(groups[reduced][best], groups[WIDE][best]),
              "policy effect at reduced width": paired(groups[reduced][best], groups[reduced][BASELINE]),
              "policy effect at width four": paired(groups[WIDE][best], groups[WIDE][BASELINE]),
              "selected reduced-width DPOP minus wide reference": paired(groups[reduced][best], groups[WIDE][BASELINE])}
    wall = {r: timing(EVAL / r) for r in deck}
    verdict = decide(arms, best, reduced)
    result_path = EVAL / "results.json"
    save(result_path, dict(arms=arms, paired_by_regime=paired_regimes, direct=direct, timing=wall,
                           vqa_decomposition={r: decomposition(EVAL / r) for r in deck}))
    verdict.update(best_single=best, reduced_width=reduced, results_sha256=fingerprint(result_path),
                   reduced_width_qualified_on_reserve=frozen["reduced_width_qualified"])
    body = ["# Stage 2.3c · Locked DEV evaluation",
            f"The frozen policy was `{best}` at `{reduced}`. Stability "
            f"{'passed' if verdict['stability_gate'] else 'failed'}. The reduced-width route "
            f"{'passed' if verdict['route_a'] else 'failed'}, and the width-four quality and search-cost route "
            f"{'passed' if verdict['route_b'] else 'failed'}. Confirmation remained sealed.",
            "The winner-SFT comparator used its archived 1e-5 learning rate. The geometry-negative DPOP arm uses "
            "load-verified positives. First-proposal metrics use the Stage 2.2d definitions."]
    for r in deck:
        body.extend([f"## {r}", table(arms[r], WIDTH_METRICS),
                     table(arms[r], ("first_proposal_geom_pass", "first_proposal_eq_pass", "first_proposal_overall_pass",
                                     "second_piece", "siglip", "dino", "eos_rate", "first_passing_root_rank", "draws_per_part"))])
    body.extend(["## Three paired comparisons", interval_table({label: {key: row for key, row in vals.items()
                 if key in ("checked_vqa", *COSTS, "placements_per_part", "checks_per_part")}
                 for label, vals in direct.items()}), "## Width-four timing"])
    for arm, line in wall[WIDE].items():
        slow = ", ".join(f"{row['endpoint']}/{row['seed']} ({row['seconds']:.3f} s)" for row in line["slowest"])
        body.append(f"- `{arm}` averaged {line['mean']:.4f} s, with median {line['median']:.4f} s. Slowest cases were {slow}.")
    (EVAL / "REPORT.md").write_text("\n\n".join(body) + "\n")
    runs = {r: sum(len(group) for group in rows.values()) for r, rows in groups.items()}
    assert all(n == 400 for n in runs.values())
    metrics = [row for r in arms.values() for row in r.values()]
    assert not sum(row["offline_replay_failure"]["numerator"] for row in metrics)
    save(EVAL / "verification.json", dict(dev_gate=verdict["gate"], runs=runs, preflight_tests=3,
         input_hashes_verified=True, count_ceilings_verified=True, all_nonempty_replayed=True,
         wall_time_overruns=sum(int(row["wall_time_overrun"]["numerator"]) for row in metrics),
         confirmation_access="NONE_IN_THIS_EXECUTION"))
    save(EVAL / "eval_decision.json", verdict)
    print("Stage 2.3c DEV gate", verdict["gate"], flush=True)


if __name__ == "__main__":
    main()

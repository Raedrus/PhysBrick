"""Register the fresh reserve panel, measure widths, and freeze one DEV candidate."""

import argparse
from collections import Counter

from attachments import digest
from checked_io import save
from stage11_enroll import Registry, captions_for
from stage22b_common import CAL, arm_summaries
from stage22b_train import adapter_hashes, verify_inputs
from stage23_eval import interval_table, paired, table
from stage23b_screen import MID, SCREEN, collect, release, run_block
from stage23c_fit_9_3 import ARM, FIT_9_3, OUT
from week2 import BASE, DEV, EXCLUSION, FIT_SOURCE, GT, endpoint_path, fingerprint, read

RESERVE = OUT / "stage_reserve"
EVAL = OUT / "stage_dev_eval"
WIDTHS = ("physbrick_w1", "physbrick_w2", "physbrick_w4r2", "physbrick_w4")
REDUCED = WIDTHS[:3]
WIDE = WIDTHS[3]
COLLISION = "dpop_collision_mid"
MIXED = "dpop_mixed_mid"
EQ = "dpop_eq_mid"
ROUTE = "route_eq0_coll1"
BASELINE = "base_ref"
COSTS = ("draws", "placements", "checks", "seconds")
WIDTH_METRICS = ("checked_vqa", "all_prefix_pass", "empty_start", "checked_parts", "draws", "model_calls",
                 "placements", "checks", "seconds", "decoder_seconds", "load_check_seconds",
                 "placements_per_part", "checks_per_part", "rescue_commits", "rotated_start_commits",
                 "mean_unique_complete_per_4", "pool_exhausted_count", "early_eos_le4_count")


def reserve_cohort():
    sources = dict(reserve=BASE / "reserve_pool.json", original=BASE / "gt_corpus_audit.json",
                   revised=GT / "gt_corpus_audit.json", calibration=CAL / "cal_cohort.json",
                   sweetspot=SCREEN / "screen_cohort.json", harvest=BASE / "harvest_cohort.json",
                   protected=EXCLUSION, dev=DEV, fit=FIT_SOURCE)
    reserve = set(read(sources["reserve"])["family_ids"])
    scanned = reserve & {row["family"] for row in read(sources["original"])["checks"]}
    calibration = {c["family"] for c in read(sources["calibration"])["cases"]}
    previous = {c["family"] for c in read(sources["sweetspot"])["cases"]}
    assert (len(reserve), len(scanned), len(calibration), len(previous)) == (2775, 500, 60, 60)
    assert not (calibration & previous or scanned & (calibration | previous))
    remaining = reserve - scanned - calibration - previous
    assert len(remaining) == 2155 and remaining <= set(read(FIT_SOURCE)["fit_families"])
    protected = set(read(EXCLUSION)["family_ids"])
    assert len(protected) == 144
    for label in ("revised", "harvest", "dev"):
        rows = read(sources[label])
        protected.update(row["family"] for row in rows.get("cases", rows.get("checks", [])))
        protected.update(rows.get("reserve_scanned_ids", []))
    assert not remaining & protected
    salt = "physbrick-startup-width-v1/"
    chosen = sorted(remaining, key=lambda f: (digest(salt + f), f))[:60]
    audit = dict(remaining=len(remaining), removed_scanned=500, removed_calibration=60,
                 removed_sweetspot=60, protected_overlap=0, salt=salt, families=chosen,
                 source_sha256={str(path): fingerprint(path) for path in sources.values()})
    path, receipt = RESERVE / "reserve_cohort.json", RESERVE / "reserve_split_audit.json"
    if path.is_file():
        assert read(receipt) == audit and [c["family"] for c in read(path)["cases"]] == chosen
    else:
        registry = Registry()
        captions = captions_for(registry, chosen)
        save(receipt, audit)
        save(path, dict(cases=[dict(id=f"R{i:02d}", family=f, source=registry.rows[f]["raw_source_id"],
                                   caption=captions[f]) for i, f in enumerate(chosen, 1)]))
    return path


def mid_adapter(arm):
    decision = read(MID / "training_decision.json")
    assert decision["gate"]
    path = MID / arm / "step_150/adapter"
    expected = decision["arms"][arm]["checkpoint"]
    assert adapter_hashes(path) == expected
    return path, expected["adapter_model.safetensors"]


def single_models():
    policies = {BASELINE: (None, None), COLLISION: mid_adapter(COLLISION), MIXED: mid_adapter(MIXED)}
    decision = read(FIT_9_3 / "fit_decision.json")
    if decision["fit_9_3_eligible"]:
        path = FIT_9_3 / ARM / "step_150/adapter"
        assert adapter_hashes(path) == decision["checkpoint"]
        policies[ARM] = path, decision["checkpoint"]["adapter_model.safetensors"]
    return policies


def non_time_receipt(value):
    if isinstance(value, dict):
        return {k: non_time_receipt(v) for k, v in value.items() if not k.endswith("seconds")}
    if isinstance(value, list):
        return [non_time_receipt(row) for row in value]
    return value


def diagnostic_receipt(root, cohort, arms):
    matched, totals = 0, Counter()
    for case in read(cohort)["cases"]:
        for seed in (0, 1):
            routed = read(endpoint_path(root, ROUTE, case, seed))
            collision = read(endpoint_path(root, COLLISION, case, seed))
            calls = routed["routed_calls"]
            assert len(calls) == routed["model_calls"] and calls[0]["depth"] == 0
            for call in calls:
                expected = EQ if call["depth"] == 0 else COLLISION
                assert call["arm"] == expected
                totals[expected] += call["seconds"]
            if routed["depth"] and collision["depth"] and routed["program"].splitlines()[0] == collision["program"].splitlines()[0]:
                matched += 1
                assert routed["menus"][1:2] == collision["menus"][1:2]
                assert non_time_receipt(routed["trace"][1:2]) == non_time_receipt(collision["trace"][1:2])
    return dict(identical_root_pairs=matched, decode_seconds_per_run={arm: total / 120 for arm, total in totals.items()},
                outcomes={arm: dict(root_pass=arms[arm]["all_prefix_pass"]["mean"],
                   second_piece=arms[arm]["second_piece"]["mean"], checked_vqa=arms[arm]["checked_vqa"]["mean"],
                   conditional_attachment_pass=arms[arm]["second_piece"]["numerator"] / arms[arm]["all_prefix_pass"]["numerator"]
                   if arms[arm]["all_prefix_pass"]["numerator"] else None) for arm in (ROUTE, COLLISION)})


def mean(group, metric):
    return group[metric]["mean"]


def qualify_width(row, wide):
    return dict(vqa=mean(row, "checked_vqa") >= mean(wide, "checked_vqa") - .01,
                stability=mean(row, "all_prefix_pass") >= mean(wide, "all_prefix_pass") - .02,
                replay=row["offline_replay_failure"]["numerator"] == 0,
                **{key: mean(row, key) < mean(wide, key) for key in COSTS})


def select(arms, native, policies):
    order = (ARM, MIXED, COLLISION)
    wide = arms[WIDE]
    checks = {}
    for name in order:
        if name not in policies:
            continue
        row = wide[name]
        diversity = mean(row, "mean_unique_complete_per_4")
        checks[name] = dict(replay=row["offline_replay_failure"]["numerator"] == 0,
                            stability=mean(row, "all_prefix_pass") >= mean(wide[BASELINE], "all_prefix_pass") - .02,
                            diversity=diversity is not None and diversity >= 3.20)
    available = [name for name in order if name in checks and all(checks[name].values())]
    winner = max(available, key=lambda name: (mean(wide[name], "checked_vqa"),
                 -mean(wide[name], "checks_per_part"), mean(native[name], "checked_vqa")), default=None)
    tests = {name: {r: qualify_width(arms[r][name], wide[name]) for r in REDUCED} for name in policies}
    chosen, qualified = None, False
    if winner:
        passes = [r for r in REDUCED if all(tests[winner][r].values())]
        qualified = bool(passes)
        if qualified:
            chosen = min(passes, key=lambda r: (mean(arms[r][winner], "seconds"), -mean(arms[r][winner], "checked_vqa")))
        else:
            chosen = max(REDUCED[1:], key=lambda r: mean(arms[r][winner], "checked_vqa"))
    return dict(advance_to_dev=winner is not None, best_single=winner, reduced_width=chosen,
                reduced_width_qualified=qualified, eligibility=checks, width_qualification=tests,
                fit_9_3_eligible=ARM in policies, adapter_sha256={arm: cfg[1] for arm, cfg in policies.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from test_stage23c import require_tests
    require_tests()
    if RESERVE.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing reserve study")
    if (RESERVE / "reserve_decision.json").exists():
        return
    reference, input_hashes = verify_inputs()
    cohort = reserve_cohort()
    singles = single_models()
    policies = {**singles, EQ: mid_adapter(EQ), ROUTE: singles[COLLISION]}
    width_deck = {regime: list(singles) for regime in WIDTHS}
    native_deck = [*singles, ROUTE]
    models = {}
    run_block(RESERVE, cohort, reference, width_deck, policies, models)
    run_block(RESERVE, cohort, reference, {"native_w1": native_deck}, policies, models,
              root_routes={ROUTE: {"root": EQ, "body": COLLISION}})
    release(models)
    groups = {regime: collect(RESERVE / regime, singles) for regime in WIDTHS}
    native_group = collect(RESERVE / "native_w1", {arm: policies[arm] for arm in native_deck})
    arms = {regime: arm_summaries(group) for regime, group in groups.items()}
    native = arm_summaries(native_group)
    routing = diagnostic_receipt(RESERVE / "native_w1", cohort, native)
    verdict = select(arms, native, singles)
    direct = {f"{name} {regime} minus {name} {WIDE}": paired(groups[regime][name], groups[WIDE][name])
              for name in singles for regime in REDUCED}
    matched = {f"{name} minus {BASELINE} at {regime}": paired(group[name], group[BASELINE])
               for regime, group in groups.items() for name in singles if name != BASELINE}
    results = RESERVE / "results.json"
    save(results, dict(arms=arms, native_w1=native, within_policy=direct, same_width=matched,
         root_routing=dict(routing, paired=paired(native_group[ROUTE], native_group[COLLISION])),
         cohort_sha256=fingerprint(cohort), input_sha256=input_hashes))
    verdict.update(results_sha256=fingerprint(results), cohort_sha256=fingerprint(cohort))
    body = ["# Stage 2.3c · TRAIN reserve width frontier",
            f"Selected single-model policy `{verdict['best_single']}` and reduced width `{verdict['reduced_width']}`. "
            f"The reduced width {'met' if verdict['reduced_width_qualified'] else 'missed'} the reserve efficiency criteria.",
            "`dpop_collision_mid` is verified-positive, geometry-negative DPOP. Each single-model width uses 120 runs.",
            "## Native width one and root-routing diagnostic",
            table(native, ("all_prefix_pass", "second_piece", "first_proposal_eq_pass",
                           "first_proposal_overall_pass", "checked_vqa", "decoder_seconds")),
            f"Next-step proposals and check receipts matched on all {routing['identical_root_pairs']} identical-root pairs. "
            f"Conditional attachment PASS was {routing['outcomes'][ROUTE]['conditional_attachment_pass']} for routing "
            f"and {routing['outcomes'][COLLISION]['conditional_attachment_pass']} for the control. "
            f"Routed decode time per run by checkpoint was `{routing['decode_seconds_per_run']}` seconds."]
    for regime in WIDTHS:
        body.extend([f"## {regime}", table(arms[regime], WIDTH_METRICS)])
    body.extend(["## Paired width comparisons",
                 interval_table({label: {key: v for key, v in rows.items() if key in ("checked_vqa", *COSTS)}
                                 for label, rows in direct.items()})])
    (RESERVE / "REPORT.md").write_text("\n\n".join(body) + "\n")
    save(RESERVE / "reserve_decision.json", verdict)
    print("reserve selection", verdict["best_single"], verdict["reduced_width"], flush=True)


if __name__ == "__main__":
    main()

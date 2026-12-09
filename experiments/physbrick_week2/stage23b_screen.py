"""Screen checkpoints using the fixed-prefix probe and the registered width frontier."""

import argparse
import gc
from pathlib import Path
from time import monotonic

import torch

from attachments import digest
from checked_io import save
from controller import generate
from generate import policy_for
from joint_coverage import JointMenus
from stage11_enroll import Registry, captions_for
from stage22b_common import CAL, TRAIN, arm_summaries, checked_adapter, load_merged_model, score_regime
from stage22b_train import verify_inputs
from stage23_eval import interval_table, paired, table
from stage23b_probe import probe
from week2 import (BASE, DEV, EXCLUSION, FIT_SOURCE, GT, LIMITS, OUT as WEEK2, PROFILES, TABLE, certify,
                   endpoint_path, fingerprint, load_endpoint, read, recount, require_reference)

OUT = WEEK2.parent / "physbrick_sweetspot_20261209"
SCREEN = OUT / "stage23b_screen"
MID = OUT / "stage23b_train_mid"
EVAL = OUT / "stage23b_eval"
REGIMES = {"native_w1": ("native", 1, None), "native_w4": ("native", 4, None),
           "physbrick_w1": ("catalogue", 1, None), "physbrick_w2": ("catalogue", 2, None),
           "physbrick_w4r2": ("catalogue", 2, 4), "physbrick_w4": ("catalogue", 4, None)}
FRONTIER = ("native_w4", "physbrick_w2", "physbrick_w4r2", "physbrick_w4")


def screen_cohort():
    sources = dict(reserve=BASE / "reserve_pool.json", previous=BASE / "gt_corpus_audit.json",
                   calibration=CAL / "cal_cohort.json", revised=GT / "gt_corpus_audit.json",
                   harvest=BASE / "harvest_cohort.json", protected=EXCLUSION, dev=DEV, fit=FIT_SOURCE)
    reserve = set(read(sources["reserve"])["family_ids"])
    scanned = reserve & {row["family"] for row in read(sources["previous"])["checks"]}
    prior = {row["family"] for row in read(sources["calibration"])["cases"]}
    assert len(reserve) == 2775 and len(scanned) == 500 and len(prior) == 60 and prior <= reserve - scanned
    remaining = reserve - scanned - prior
    assert len(remaining) == 2215 and remaining <= set(read(FIT_SOURCE)["fit_families"])
    denied = set(read(EXCLUSION)["family_ids"])
    assert len(denied) == 144
    for src in ("dev", "harvest", "revised"):
        file = read(sources[src])
        denied.update(row["family"] for row in file.get("cases", file.get("checks", [])))
        denied.update(file.get("reserve_scanned_ids", []))
    assert not remaining & denied
    salt = "physbrick-sweetspot-screen-v1/"
    chosen = sorted(remaining, key=lambda family: (digest(salt + family), family))[:60]
    audit = dict(salt=salt, selected=chosen, eligible=len(remaining), excluded_scanned=500, excluded_calibration=60,
                 input_sha256={str(path): fingerprint(path) for path in sources.values()}, overlap=0)
    path, audit_path = SCREEN / "screen_cohort.json", SCREEN / "screen_split_audit.json"
    if path.exists():
        assert read(audit_path) == audit
        assert [case["family"] for case in read(path)["cases"]] == chosen
    else:
        registry = Registry()
        captions = captions_for(registry, chosen)
        save(audit_path, audit)
        save(path, dict(cases=[dict(id=f"S{i:02d}", family=f, source=registry.rows[f]["raw_source_id"],
                                   caption=captions[f]) for i, f in enumerate(chosen, 1)]))
    return path


def saved_policies():
    configs = {f"{arm}_{step:03d}": (arm, step) for arm in ("dpop_eq", "dpop_mixed", "dpop_collision")
               for step in (75, 150)}
    configs["winner_sft_noeos_150"] = ("winner_sft_noeos", 150)
    policies = {"base_ref": (None, None), **{name: checked_adapter(*cfg) for name, cfg in configs.items()}}
    comparisons = {name: f"dpop_collision_{step:03d}" for name, (arm, step) in configs.items()
                   if arm in ("dpop_eq", "dpop_mixed")}
    return policies, comparisons


def get_model(models, reference, arm, policies):
    if arm not in models:
        models[arm] = load_merged_model(reference, policies[arm][0])
    return models[arm]


def route_draft(body_draft, root_draft=None, receipts=None, *, body_arm=None, root_arm=None):
    if root_draft is None:
        return body_draft

    def draft(caption, state, seed, width):
        at_root = state.depth == 0
        start = monotonic()
        draws = (root_draft if at_root else body_draft)(caption, state, seed, width)
        receipts.append(dict(depth=state.depth, arm=root_arm if at_root else body_arm,
                             seconds=monotonic() - start))
        return draws

    return draft


def run_block(out, cohort, reference, plan, policies, models, *, root_routes=None):
    """Interleave both policy and width in every family and seed block."""
    root_routes = root_routes or {}
    deck = [(regime, arm) for regime, arms in plan.items() for arm in arms]
    assert all(regime == "native_w1" for regime, arm in deck if arm in root_routes)
    cases = read(cohort)["cases"]
    for regime, arms in plan.items():
        root = out / regime
        config = dict(cohort_sha256=fingerprint(cohort), reference=reference, regime=list(REGIMES[regime]),
                      seeds=[0, 1], limits=LIMITS, policies={arm: policies[arm][1] for arm in arms},
                      inputs={str(p): fingerprint(p) for p in (TABLE, PROFILES)})
        if routes := {arm: {part: [policy, policies[policy][1]] for part, policy in root_routes[arm].items()}
                      for arm in arms if arm in root_routes}:
            config["root_routes"] = routes
        path = root / "registration.json"
        if path.exists():
            assert read(path) == config and read(root / "dev_cohort.json") == read(cohort)
        else:
            save(root / "dev_cohort.json", read(cohort))
            save(path, config)
    table_data = read(TABLE)
    pairs = JointMenus(read(PROFILES)).get
    for i, case in enumerate(cases):
        for seed in (0, 1):
            offset = (2 * i + seed) % len(deck)
            for regime, arm in deck[offset:] + deck[:offset]:
                path = endpoint_path(out / regime, arm, case, seed)
                mode, width, root_width = REGIMES[regime]
                if path.exists():
                    row = load_endpoint(path, case, seed)
                    assert (row["adapter"], row["queue_limit"], row["root_queue_limit"]) == (policies[arm][1], width, root_width)
                    continue
                route = root_routes.get(arm)
                body_arm = route["body"] if route else arm
                model, tok = get_model(models, reference, body_arm, policies)
                native_first = mode == "catalogue"
                draft, menu, pending = policy_for(model, tok, mode, table_data, {}, seed, pair_menu=pairs,
                                                  native_first=native_first)
                if route:
                    root_model, root_tok = get_model(models, reference, route["root"], policies)
                    root_draft, _, _ = policy_for(root_model, root_tok, mode, table_data, {}, seed, pair_menu=pairs,
                                                 native_first=False)
                    routed_calls = []
                    draft = route_draft(draft, root_draft, routed_calls, body_arm=body_arm, root_arm=route["root"])
                state, row = generate(case["caption"], draft, policy=menu, seed=seed, mechanics=True,
                                      queue_limit=width, root_queue_limit=root_width, root_select=native_first,
                                      pending_requirement=pending, full_slates=True, record_draws=True, **LIMITS)
                row.update(caption=case["caption"], family=case["family"], seed=seed, arm=arm, queue_limit=width,
                           root_queue_limit=root_width, adapter=policies[arm][1], root_select=native_first,
                           mechanics_online=True)
                if route:
                    row["routed_calls"] = routed_calls
                recount(row)
                certify(path, state, row, True)
        if (i + 1) % 5 == 0 or i + 1 == len(cases):
            print(out.name, f"{i+1}/{len(cases)} families", tuple(plan), flush=True)


def collect(root, policies):
    from audit_dpop_gates import online_load_calls
    from diagnose_quality_gate import committed_sources

    groups = score_regime(root, policies)
    for vis in read(root / "visual/endpoints.json"):
        run = read(Path(vis["endpoint"]))
        key = (run["family"], run["seed"])
        m = groups[run["arm"]][key]
        root_draws = run["menus"][0]["draws"]
        rank = 0
        if run["depth"]:
            if run["root_select"]:
                rank, = [a["rank"] for a in run["menus"][1]["attempts"] if a.get("accepted")]
            else:
                action = next(event["actions"][0] for event in run["trace"] if event["committed"])
                rank = next(i for i, d in enumerate(root_draws, 1) if d["text"] == action)
        source = committed_sources(run)
        seconds = sum(x["check_seconds"] for x in online_load_calls(run))
        m.update(load_check_seconds=(seconds, 1), empty_start=(int(not run["depth"]), 1),
                 first_passing_root_rank=(rank, int(rank > 0)),
                 rescue_commits=(source["catalogue_rescue"], 1), rotated_start_commits=(source["rotated_start"], 1),
                 **{f"root_rank_{i}": (int(rank == i), 1) for i in range(1, 5)})
    return groups


def release(models):
    models.clear()
    gc.collect()
    torch.cuda.empty_cache()


def value(group, metric):
    x = group[metric]["mean"]
    return x if x is not None else -float("inf")


def first_gate(arm, control, probe_data, native):
    overall = probe_data["overall"]["arms"]
    root = probe_data["depth_0"]["arms"]
    return dict(probe_joint_vs_base=value(overall[arm], "joint_pass") >= value(overall["base_ref"], "joint_pass") + .04,
                probe_joint_vs_collision=value(overall[arm], "joint_pass") >= value(overall[control], "joint_pass"),
                probe_eq_vs_collision=value(overall[arm], "cond_eq_pass") >= value(overall[control], "cond_eq_pass") + .02,
                probe_root=value(root[arm], "joint_pass") >= value(root[control], "joint_pass"),
                native_joint=value(native[arm], "first_proposal_overall_pass") >= value(native[control], "first_proposal_overall_pass"),
                native_eq=value(native[arm], "first_proposal_eq_pass") >= value(native[control], "first_proposal_eq_pass") + .02,
                native_vqa=value(native[arm], "checked_vqa") > value(native["base_ref"], "checked_vqa"),
                native_stability=stability(native, arm))


def stability(regime, arm):
    return (value(regime[arm], "all_prefix_pass") >= value(regime["base_ref"], "all_prefix_pass") - .02
            and regime[arm]["offline_replay_failure"]["numerator"] == 0)


def second_gate(arm, scores):
    native, wide = scores["native_w4"], scores["physbrick_w4"]
    return dict(native_joint=value(native[arm], "first_proposal_overall_pass") > value(native["base_ref"], "first_proposal_overall_pass"),
                native_vqa=value(native[arm], "checked_vqa") > value(native["base_ref"], "checked_vqa"),
                diversity=value(wide[arm], "mean_unique_complete_per_4") >= 3.20,
                wide_vqa=value(wide[arm], "checked_vqa") >= value(wide["base_ref"], "checked_vqa") - .005,
                wide_checks=value(wide[arm], "checks_per_part") < value(wide["base_ref"], "checks_per_part"),
                stability=all(stability(scores[regime], arm) for regime in FRONTIER))


def run_screen(out, policies, controls, steps, *, is_mid=False):
    if (out / "screen_decision.json").exists():
        return read(out / "screen_decision.json")
    cohort = screen_cohort()
    reference = require_reference()
    models = {}
    # Each phase has its own registration. The mid-study reuses compatible stock results.
    reference_root = SCREEN / "probe_reference"
    if not is_mid:
        run_block(reference_root, cohort, reference, {"native_w4": ["base_ref"]}, policies, models)
    pairs = [(arm, opponent) for arm in controls for opponent in ("base_ref", controls[arm])]
    if is_mid:
        target = out / "probe/base_ref"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to((SCREEN / "probe/base_ref").resolve(), target_is_directory=True)
    for arm in policies:
        if not is_mid or arm != "base_ref":
            get_model(models, reference, arm, policies)
    probes = probe(reference_root / "native_w4", out, models, policies, pairs)
    active = {arm: cfg for arm, cfg in policies.items() if not is_mid or arm != "base_ref"}
    run_block(out / "stage_1b", cohort, reference, {"native_w1": list(active)}, policies, models)
    release(models)
    native = collect(out / "stage_1b/native_w1", active)
    if is_mid:
        native["base_ref"] = decode_group(read(SCREEN / "screen_results.json")["native_w1_base"])
    summary = arm_summaries(native)
    gates = {arm: first_gate(arm, opponent, probes, summary) for arm, opponent in controls.items()}
    survivors = [arm for arm, checks in gates.items() if all(checks.values())]
    final_gates, scores, frontier_pairs = {}, {}, {}
    if survivors:
        reuse = {}
        if is_mid:
            for regime in FRONTIER:
                old_path = SCREEN / "screen_results.json"
                cached = read(old_path)["frontier_base"].get(regime)
                if cached is not None:
                    reuse[regime] = decode_group(cached)
            if "native_w4" not in reuse:
                reuse["native_w4"] = collect(SCREEN / "probe_reference/native_w4", {"base_ref": (None, None)})["base_ref"]
        config = {regime: [*(() if regime in reuse else ("base_ref",)), *survivors] for regime in FRONTIER}
        run_block(out / "stage_1d", cohort, reference, config, policies, models)
        release(models)
        raw = {}
        for regime, arms in config.items():
            raw[regime] = collect(out / "stage_1d" / regime, {arm: policies[arm] for arm in arms})
            if regime in reuse:
                raw[regime]["base_ref"] = reuse[regime]
        scores = {regime: arm_summaries(group) for regime, group in raw.items()}
        frontier_pairs = {regime: {f"{a} minus base_ref": paired(group[a], group["base_ref"]) for a in survivors}
                          for regime, group in raw.items()}
        final_gates = {arm: second_gate(arm, scores) for arm in survivors}
    passing = [arm for arm, checks in final_gates.items() if all(checks.values())]
    winner = max(passing, key=lambda arm: (value(probes["overall"]["arms"][arm], "joint_pass"),
                 value(scores["physbrick_w4"][arm], "checked_vqa"), -steps[arm], arm.startswith("dpop_eq")), default=None)
    reduced = max(("physbrick_w2", "physbrick_w4r2"), key=lambda r: value(scores[r][winner], "checked_vqa")) if winner else None
    verdict = dict(gate=winner is not None, skip_stage23b_2=winner is not None and not is_mid, best_policy=winner,
                   step=steps[winner] if winner else None, reduced_width=reduced, gate_1=gates, gate_2=final_gates,
                   matched_collision=controls[winner] if winner else None,
                   adapter_sha256=policies[winner][1] if winner else None,
                   matched_collision_sha256=policies[controls[winner]][1] if winner else None)
    save(out / "screen_results.json", dict(native_w1=summary, native_w1_base=encode_group(native["base_ref"]),
         native_paired={f"{a} minus {b}": paired(native[a], native[b]) for a, b in pairs},
         frontier=scores, frontier_paired=frontier_pairs,
         frontier_base={r: encode_group(raw[r]["base_ref"]) for r in scores}))
    body = ["# Stage 2.3b · Checkpoint screen",
            f"Gate 1 survivors: {', '.join(survivors) or 'none'}. Gate 2 survivors: {', '.join(passing) or 'none'}. "
            f"Selected checkpoint `{winner}` and reduced width `{reduced}`.",
            "The fixed-prefix estimates average state rates within each family. Conditional rates use states with a nonzero denominator.",
            table(probes["overall"]["arms"], ("geom_pass", "cond_eq_pass", "joint_pass", "eos_rate", "unknown_rate")),
            table(summary, ("first_proposal_geom_pass", "first_proposal_eq_pass", "first_proposal_overall_pass",
                            "all_prefix_pass", "second_piece", "checked_parts", "checked_vqa"))]
    if is_mid:
        body.append("Previously scored reference results were reused. The locked DEV run uses fresh cross-width timing blocks.")
    for regime in scores:
        body.extend([f"## {regime}", table(scores[regime], ("checked_vqa", "all_prefix_pass", "draws", "checks",
                     "seconds", "load_check_seconds", "empty_start", "rescue_commits", "mean_unique_complete_per_4")),
                     interval_table(frontier_pairs[regime])])
    (out / "REPORT.md").write_text("\n\n".join(body) + "\n")
    save(out / "screen_decision.json", verdict)
    print(out.name, "selected", winner, reduced, flush=True)
    return verdict


def encode_group(group):
    return [[family, seed, row] for (family, seed), row in sorted(group.items())]


def decode_group(group):
    return {(family, seed): row for family, seed, row in group}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if SCREEN.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing screen directory")
    assert read(TRAIN / "decision.json")["gate"]
    verify_inputs()
    policies, controls = saved_policies()
    run_screen(SCREEN, policies, controls, {arm: int(arm[-3:]) for arm in controls})


if __name__ == "__main__":
    main()

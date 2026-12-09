"""Evaluate the selected Stage 2.3b checkpoint and width once on exposed DEV."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from checked_io import save
from stage22b_common import arm_summaries, checked_adapter
from stage22b_train import adapter_hashes, verify_inputs
from stage23_eval import interval_table, paired, table
from stage23b_probe import probe
from stage23b_screen import EVAL, MID, OUT, SCREEN, collect, release, run_block, stability, value
from test_stage23b import require_stage23b_tests
from week2 import DEV, fingerprint, read


def frozen_policies(selection, is_mid):
    arm, control, step = (selection[k] for k in ("best_policy", "matched_collision", "step"))
    if is_mid:
        trained = read(MID / "training_decision.json")
        assert trained["gate"] and step == 150
        models = []
        for name in (arm, control):
            folder = MID / name / "step_150/adapter"
            assert adapter_hashes(folder) == trained["arms"][name]["checkpoint"]
            models.append((folder, fingerprint(folder / "adapter_model.safetensors")))
        selected, collision = models
    else:
        selected = checked_adapter(arm.rsplit("_", 1)[0], step)
        collision = checked_adapter("dpop_collision", step)
    assert selected[1] == selection["adapter_sha256"] and collision[1] == selection["matched_collision_sha256"]
    return {"base_ref": (None, None), "winner_sft_noeos": checked_adapter("winner_sft_noeos", step),
            "matched_collision": collision, "best_policy": selected}


def gate(scores, probed, reduced):
    def comparison(regime):
        row = scores[regime]
        best, base, collision = (row[arm] for arm in ("best_policy", "base_ref", "matched_collision"))
        return dict(joint_vs_base=value(best, "first_proposal_overall_pass") >= value(base, "first_proposal_overall_pass") + .03,
                    joint_vs_collision=value(best, "first_proposal_overall_pass") >= value(collision, "first_proposal_overall_pass"),
                    conditional_vs_collision=value(best, "first_proposal_eq_pass") > value(collision, "first_proposal_eq_pass"),
                    vqa_vs_base=value(best, "checked_vqa") > value(base, "checked_vqa"))

    overall = probed["overall"]["arms"]
    result = {name: comparison(name) for name in ("native_w1", "native_w4")}
    result["probe"] = dict(joint_vs_base=value(overall["best_policy"], "joint_pass") > value(overall["base_ref"], "joint_pass"),
                           joint_vs_collision=value(overall["best_policy"], "joint_pass") >= value(overall["matched_collision"], "joint_pass"),
                           conditional_vs_collision=value(overall["best_policy"], "cond_eq_pass") > value(overall["matched_collision"], "cond_eq_pass"))
    stable = {regime: stability(rows, "best_policy") for regime, rows in scores.items()}
    standalone = all(all(row.values()) for row in result.values())
    r, wide = scores[reduced], scores["physbrick_w4"]
    base, best, candidate = wide["base_ref"], wide["best_policy"], r["best_policy"]
    floor = value(base, "checked_vqa") - .01
    costs = ("draws", "placements", "checks", "seconds")
    route_a = dict(quality_floor=value(candidate, "checked_vqa") >= floor,
                   same_width_quality=value(candidate, "checked_vqa") > value(r["base_ref"], "checked_vqa"),
                   **{key: value(candidate, key) < value(base, key) for key in costs})
    route_b = {f"quality_vs_{arm}": value(best, "checked_vqa") > value(wide[arm], "checked_vqa")
               for arm in ("base_ref", "winner_sft_noeos", "matched_collision")}
    route_b.update({key: value(best, key) < value(base, key) for key in ("placements_per_part", "checks_per_part")})
    passed_a, passed_b = all(route_a.values()), all(route_b.values())
    reference_width_only = value(r["base_ref"], "checked_vqa") >= floor and all(
        value(r["base_ref"], k) <= value(candidate, k) for k in costs)
    return dict(gate=all(stable.values()) and standalone and (passed_a or passed_b), stability=stable,
                standalone=standalone, standalone_checks=result, route_a=passed_a, route_b=passed_b,
                route_a_checks=route_a, route_b_checks=route_b, reduced_width_floor=floor,
                width_saving_available_to_reference=reference_width_only)


def decomposition(root):
    groups = defaultdict(dict)
    for row in read(root / "visual/endpoints.json"):
        groups[row["arm"]][(row["family"], row["seed"])] = row
    result = {}
    baseline = groups["base_ref"]
    for arm, rows in groups.items():
        if arm == "base_ref":
            continue
        parts = {name: [] for name in ("new_pass", "lost_pass", "joint_pass", "joint_empty")}
        for key, row in rows.items():
            ref = baseline[key]
            name = {(True, False): "new_pass", (False, True): "lost_pass", (True, True): "joint_pass",
                    (False, False): "joint_empty"}[row["nominal"], ref["nominal"]]
            parts[name].append(row["checked_vqa"] - ref["checked_vqa"])
        result[arm] = {name: dict(n=len(ds), delta_contribution=sum(ds) / len(rows)) for name, ds in parts.items()}
    return result


def timing(root):
    groups = defaultdict(list)
    for row in read(root / "visual/endpoints.json"):
        groups[row["arm"]].append(dict(seconds=row["seconds"], endpoint=Path(row["endpoint"]).stem, seed=row["seed"]))
    return {arm: dict(median=median(r["seconds"] for r in rows), mean=sum(r["seconds"] for r in rows) / len(rows),
                      slowest=sorted(rows, key=lambda row: -row["seconds"])[:5]) for arm, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if EVAL.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing DEV evaluation")
    if (EVAL / "eval_decision.json").exists():
        raise FileExistsError("DEV decision already saved")
    require_stage23b_tests()
    reference, inputs = verify_inputs()
    screening = SCREEN / "screen_decision.json"
    is_mid = not read(screening)["gate"]
    if is_mid:
        screening = MID / "screen_decision.json"
    selection = read(screening)
    assert selection["gate"], "No checkpoint passed the screen"
    reduced = selection["reduced_width"]
    assert reduced in ("physbrick_w2", "physbrick_w4r2")
    policies = frozen_policies(selection, is_mid)
    chart = {regime: list(policies) for regime in ("native_w1", "native_w4", "physbrick_w1", reduced, "physbrick_w4")}
    protocol = dict(selection=selection, selection_sha256=fingerprint(screening), frozen_inputs=inputs,
                    adapters={arm: cfg[1] for arm, cfg in policies.items()}, regimes=chart)
    reg_file = EVAL / "registration.json"
    if reg_file.exists():
        assert read(reg_file) == protocol
    else:
        save(reg_file, protocol)
    models = {}
    run_block(EVAL, DEV, reference, chart, policies, models)
    control = ("base_ref", "winner_sft_noeos", "matched_collision")
    probed = probe(EVAL / "native_w4", EVAL, models, policies, [("best_policy", arm) for arm in control])
    release(models)
    raw = {regime: collect(EVAL / regime, policies) for regime in chart}
    scores = {regime: arm_summaries(group) for regime, group in raw.items()}
    paired_by_regime = {r: {f"best_policy minus {a}": paired(group["best_policy"], group[a]) for a in control}
                        for r, group in raw.items()}
    direct = {
        "reduced reference minus wide reference": paired(raw[reduced]["base_ref"], raw["physbrick_w4"]["base_ref"]),
        "reduced DPOP minus reduced reference": paired(raw[reduced]["best_policy"], raw[reduced]["base_ref"]),
        "reduced DPOP minus wide reference": paired(raw[reduced]["best_policy"], raw["physbrick_w4"]["base_ref"]),
    }
    verdict = gate(scores, probed, reduced)
    save(EVAL / "results.json", dict(arms=scores, paired=paired_by_regime, direct=direct,
         timing={name: timing(EVAL / name) for name in chart}, vqa_decomposition={name: decomposition(EVAL / name) for name in chart}))
    verdict.update(selected=selection["best_policy"], reduced_width=reduced, results_sha256=fingerprint(EVAL / "results.json"))
    body = ["# Stage 2.3b · Locked DEV evaluation",
            f"The DEV gate {'passed' if verdict['gate'] else 'failed'}. Selected `{verdict['selected']}` at `{reduced}`. "
            f"Standalone {'passed' if verdict['standalone'] else 'failed'}. "
            f"Reduced-width route {'passed' if verdict['route_a'] else 'failed'}. "
            f"Wide search-cost route {'passed' if verdict['route_b'] else 'failed'}. Confirmation stayed sealed.",
            table(probed["overall"]["arms"], ("joint_pass", "geom_pass", "cond_eq_pass", "eos_rate", "unknown_rate"))]
    if is_mid:
        body.append("The winner-SFT control used the archived 1e-5 training learning rate.")
    for regime in chart:
        body.extend([f"## {regime}", table(scores[regime], ("checked_vqa", "all_prefix_pass", "first_proposal_eq_pass",
                      "first_proposal_overall_pass", "draws", "placements", "checks", "seconds", "load_check_seconds")),
                     interval_table(paired_by_regime[regime])])
    body.extend(["## Width and policy comparisons", interval_table(direct)])
    (EVAL / "REPORT.md").write_text("\n\n".join(body) + "\n")
    verified = {name: sum(len(group) for group in rows.values()) for name, rows in raw.items()}
    assert all(n == 400 for n in verified.values())
    over = sum(int(metrics["wall_time_overrun"]["numerator"]) for r in scores.values() for metrics in r.values())
    save(EVAL / "verification.json", dict(verification_passed=True, dev_gate=verdict["gate"], runs=verified,
         all_nonempty_replayed=True, count_ceilings_verified=True, wall_time_overruns=over,
         confirmation_access="NONE_IN_THIS_EXECUTION"))
    save(EVAL / "eval_decision.json", verdict)
    print("Stage 2.3b DEV gate", verdict["gate"], flush=True)


if __name__ == "__main__":
    main()

"""Compare online geometry-only selection with online nominal load checks."""
import argparse
from collections import Counter

from checked_io import save
from stage11_enroll import OUT, read
from stage12_run import DEV, STAGE as ROOT_STAGE, comparison, endpoint_metrics, evaluate, formatted_intervals
from stage12_run import formatted_means, generate_all, means, recount, setup
from stage13_attachments import DEST, PROFILES, TABLE

STAGE = OUT / "stage13_collision_vs_load"


def arm_settings(root):
    return {"collision_only": (True, root, False), "physbrick_expanded": (True, root, True)}


def audits(root, arms):
    audit, by_run = {}, {}
    for arm in arms:
        counts = Counter(PASS=0, FAIL=0, UNKNOWN=0, EMPTY=0)
        failures, stop = Counter(), Counter()
        online, offline = Counter(), Counter()
        budgets, geometry_valid = 0, 0
        for path in sorted((root / "memory_pilot" / arm).glob("*/*.json")):
            row = read(path)
            recount(row)
            state = row["offline_audit"]
            counts[state["status"]] += 1
            stop[row["stop"]] += 1
            budgets += row["stop"] == "budget" and row["placement_budget_exhausted"]
            geometry_valid += bool(row["depth"])
            if state["status"] in {"FAIL", "UNKNOWN"}:
                failures[state["status"], state["first_failing_depth"], state["reason"]] += 1
            if arm == "collision_only":
                assert row["checks"] == 0
            else:
                assert not row["depth"] or state["status"] == "PASS"
            for key in ("placements", "checks", "geometry_calls", "draws", "seconds"):
                online[key] += row[key]
            for key in ("checks", "geometry_calls", "seconds"):
                offline[key] += state[key]
            offline["separate_geometry_verification_calls"] += row.get("offline_geometry", {}).get("calls", 0)
            offline["separate_geometry_verification_seconds"] += row.get("offline_geometry", {}).get("seconds", 0.)
            by_run.setdefault((row["family"], row["seed"]), {})[arm] = row
        assert sum(counts.values()) == 100
        audit[arm] = dict(status=counts, failures=[dict(status=s, depth=d, reason=r, count=n)
                                                 for (s, d, r), n in sorted(failures.items())],
                          geometry_valid=geometry_valid, equilibrium_fail=sum(n for (s, _, r), n in failures.items()
                              if s == "FAIL" and r == "equilibrium_infeasible"),
                          stop=stop, placement_budget_stops=budgets, online=online, offline=offline)
    shared = differing_width = 0
    for pair in by_run.values():
        assert set(pair) == set(arms)
        slates = {}
        prefixes = {}
        for arm, row in pair.items():
            slates[arm] = {(m["prefix"], m["width"]): m["draws"] for m in row["menus"]
                           if m["mode"] == "proposal_batch"}
            prefixes[arm] = {p for p, _ in slates[arm]}
        left, right = (slates[a] for a in arms)
        for key in left.keys() & right.keys():
            assert left[key] == right[key], "Native proposals changed on a matched prefix and width"
            shared += 1
        same_width = {p for p, _ in left.keys() & right.keys()}
        differing_width += len((prefixes["collision_only"] & prefixes["physbrick_expanded"]) - same_width)
    assert differing_width == 0
    return audit, dict(shared_matching_prefix_and_width=shared, shared_prefix_with_different_width=differing_width)


def report(root, arms):
    groups = endpoint_metrics(root)
    baseline = endpoint_metrics(ROOT_STAGE)
    assert set(groups) == set(arms) and all(len(rows) == 100 for rows in groups.values())
    all_groups = groups | baseline
    comparisons = {(a, b): comparison(groups[a], all_groups[b]) for a in arms
                   for b in ("native", "catalogue_fixed", "collision_only") if a != b}
    required = (comparisons["physbrick_expanded", b] for b in ("native", "collision_only"))
    exit_gate = all(row["all_prefix_pass"]["delta"] > 0 and row["checked_vqa"]["delta"] > 0 for row in required)
    summary = means(groups)
    audit, proposals = audits(root, arms)
    cov = read(DEST / "coverage_comparison.json")
    collision = audit["collision_only"]
    impact = collision["equilibrium_fail"] / collision["geometry_valid"] if collision["geometry_valid"] else None
    pairs = {f"{a} minus {b}": stats for (a, b), stats in comparisons.items()}
    save(root / "results.json", dict(arms=summary, paired=pairs, audits=audit, proposals=proposals,
                                     collision_geometry_valid_equilibrium_failure_fraction=impact,
                                     stage13_exit_gate=exit_gate, root_select=arms["collision_only"][1]))
    coverage_rows = ["| Joint | Directed edges | Old table | Expanded table | Old union | Expanded union |",
                     "|---|---:|---:|---:|---:|---:|"]
    for name, row in cov["counts"].items():
        coverage_rows.append("| " + " | ".join(map(str, [name, *(row[k] for k in
            ("all", "old_table", "expanded_table", "old_union", "expanded_union"))])) + " |")
    status_rows = ["| Arm | PASS | FAIL | UNKNOWN | Empty | Placement-budget stops |",
                   "|---|---:|---:|---:|---:|---:|"]
    cost_rows = ["| Arm | Online placements | Online checks | Online seconds | Offline checks | "
                 "Offline geometry calls | Offline seconds |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
    failure_rows = ["| Arm | First verdict | Depth | Reason | Count |", "|---|---|---:|---|---:|"]
    for arm, counts in audit.items():
        status_rows.append("| " + " | ".join(map(str, [arm, *(counts["status"][k] for k in
            ("PASS", "FAIL", "UNKNOWN", "EMPTY")), counts["placement_budget_stops"]])) + " |")
        online, offline = counts["online"], counts["offline"]
        cost_rows.append(f"| {arm} | {online['placements']} | {online['checks']} | {online['seconds']:.2f} | "
                         f"{offline['checks']} | "
                         f"{offline['geometry_calls'] + offline['separate_geometry_verification_calls']} | "
                         f"{offline['seconds'] + offline['separate_geometry_verification_seconds']:.2f} |")
        for failure in counts["failures"]:
            failure_rows.append(f"| {arm} | {failure['status']} | {failure['depth']} | "
                                f"`{failure['reason']}` | {failure['count']} |")
    report = [
        "# Stage 1.3 · Expanded catalogue and collision-only control",
        f"The attachment table and subtype profiles fit {cov['fit']:,} registered TRAIN families after "
        f"exclusions. Exact coverage uses both directions of every edge in the {cov['held_out']}-family holdout.",
        "\n".join(coverage_rows),
        "Both online arms used the same expanded table, profiles, model, adapter and numerical ceilings. "
        f"Frame policy was {'identity-first rotation' if arms['collision_only'][1] else 'fixed identity'}. "
        "Each decision draws four candidates while draw budget remains, with placement limits applied to evaluation. "
        "Arm order alternates across paired runs. "
        f"Native slates matched for all {proposals['shared_matching_prefix_and_width']} common prefix-width pairs. "
        f"{proposals['shared_prefix_with_different_width']} shared prefixes had different available widths.",
        f"Independent replay found equilibrium failures in {collision['equilibrium_fail']}/"
        f"{collision['geometry_valid']} geometry-valid collision-only builds. All 100 runs per arm appear in "
        "the offline outcome table and the qualified VQA denominator.",
        "\n".join(status_rows),
        "\n".join(failure_rows) if len(failure_rows) > 2 else "There were no replay failures.",
        "\n".join(cost_rows),
        formatted_means(summary),
        formatted_intervals(pairs),
        f"The Stage 1.3 Week 2 gate {'passed' if exit_gate else 'failed'}. It requires positive differences "
        "in both all-prefix pass rate and qualified VQA against native and collision-only.",
    ]
    (root / "REPORT.md").write_text("\n\n".join(report) + "\n")
    print(report[4], report[-1], flush=True)


def screen_ablation(arms, *, resume):
    counts = read(STAGE / "results.json")["audits"]
    stops = sum(r["placement_budget_stops"] for r in counts.values())
    eligible = stops > .30 * 200
    decision = STAGE / "screening_decision.json"
    if not decision.exists():
        save(decision, dict(placement_budget_stops=stops, scheduled=200, optional_arm_eligible=eligible))
    if not eligible:
        print(f"Optional screening arm skipped with {stops}/200 placement-budget stops", flush=True)
        return
    root = STAGE / "screening_ablation"
    if (root / "REPORT.md").exists():
        return
    optional = {"physbrick_separate_screen": arms["physbrick_expanded"]}
    setup(root, DEV, TABLE, PROFILES, optional, resume=resume and root.exists(),
          separate_screening=True, full_slates=True)
    generate_all(root, TABLE, PROFILES, optional, separate_screening=True, full_slates=True)
    evaluate(root, optional)
    group = endpoint_metrics(root)
    baseline = endpoint_metrics(STAGE)["physbrick_expanded"]
    paired = {"Separate screening minus main load-aware arm":
              comparison(group["physbrick_separate_screen"], baseline)}
    summary = means(group)
    save(root / "results.json", dict(arms=summary, paired=paired))
    body = [
        "# Stage 1.3 · Geometry screening ablation",
        f"Placement ceilings stopped {stops}/200 runs in the two main arms. "
        "This arm charges catalogue geometry screening to the 512-call geometry ceiling. "
        "It retains the separate 48-placement, 48-load-check and 48-draw ceilings.",
        formatted_means(summary), formatted_intervals(paired),
    ]
    (root / "REPORT.md").write_text("\n\n".join(body) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    arms = arm_settings(read(ROOT_STAGE / "results.json")["carry_root_select"])
    if not (STAGE / "REPORT.md").exists():
        setup(STAGE, DEV, TABLE, PROFILES, arms, resume=args.resume, full_slates=True)
        generate_all(STAGE, TABLE, PROFILES, arms, full_slates=True)
        evaluate(STAGE, arms)
        report(STAGE, arms)
    screen_ablation(arms, resume=args.resume)


if __name__ == "__main__":
    main()

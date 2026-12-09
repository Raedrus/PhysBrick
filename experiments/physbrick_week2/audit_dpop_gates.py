"""Attribute the DPOP gate results using archived DEV endpoints and online receipts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

from checked_io import save
from diagnose_quality_gate import committed_sources
from stage22b_common import EVAL
from stage23_eval import first_proposals, paired
from week2 import HARVEST, fingerprint, jsonl, read, recount


def load_regime(regime):
    root = (EVAL / regime).resolve()
    arms = defaultdict(dict)
    for visual in read(root / "visual/endpoints.json"):
        path = Path(visual["endpoint"])
        assert path.is_relative_to(root) and fingerprint(path) == visual["endpoint_sha256"]
        run = read(path)
        recount(run)
        key = (run["family"], run["seed"])
        assert key == (visual["family"], visual["seed"]) and key not in arms[run["arm"]]
        assert visual["arm"] == run["arm"] and visual["nominal"] == (run["offline_audit"]["status"] == "PASS")
        arms[run["arm"]][key] = run, visual, path.stem
    expected = {(c["family"], s) for c in read(root / "dev_cohort.json")["cases"] for s in (0, 1)}
    assert len(expected) == 100 and len(arms) == 4 and all(rows.keys() == expected for rows in arms.values())
    return arms


def native_width_one(run):
    events = iter(run["trace"])
    output = {}
    for menu in run["menus"]:
        assert menu["mode"] == "proposal_batch"
        draw, = menu["draws"]
        prefix = menu["prefix"]
        if draw["eos"]:
            verdict = "EOS"
        elif not draw["complete"]:
            verdict = "INCOMPLETE"
        else:
            step, = next(events)["steps"]
            assert step["action"] == draw["text"]
            verdict = step["load"]["status"] if step["geometry"] == "PASS" else step["geometry"]
        assert prefix not in output
        output[prefix] = verdict, draw["text"]
    assert next(events, None) is None
    return output


def prefix_depth(prefix):
    return sum("|" in line for line in prefix.splitlines())


def native_comparison(arms):
    results = {}
    probes = {arm: {key: native_width_one(row) for key, (row, _, _) in group.items()}
              for arm, group in arms.items()}
    for arm, group in probes.items():
        depths = defaultdict(Counter)
        for prefixes in group.values():
            for prefix, (verdict, _) in prefixes.items():
                depth = prefix_depth(prefix)
                depths[min(depth, 2)].update([verdict])
        results[arm] = depths
    mixed = probes["best_dpop"]
    exact = {}
    for arm in ("base_ref", "dpop_collision"):
        strata = defaultdict(Counter)
        for key, left in mixed.items():
            right = probes[arm][key]
            for prefix in left.keys() & right.keys():
                status, action = left[prefix]
                control, other = right[prefix]
                counts = strata["continuation" if prefix else "root"]
                counts.update(["n", f"joint_pass_{int(status == 'PASS')}/{int(control == 'PASS')}"])
                counts["mixed_pass"] += status == "PASS"
                counts["control_pass"] += control == "PASS"
                counts["same_action"] += action == other
        exact[arm] = strata
    return dict(verdicts_by_depth_0_1_2plus=results, exact_shared_prefixes=exact)


def online_load_calls(run):
    events = []
    for menu in run["menus"]:
        if menu["mode"] == "native_first":
            events.extend(menu["attempts"])
        if menu["mode"] == "root_frame":
            events.extend([menu["root"], *menu["attempts"]])
    events.extend(row for event in run["trace"] for row in event["steps"] if not row.get("reused_check"))
    calls = [event["load"] for event in events if "load" in event]
    assert len(calls) == run["checks"]
    return calls


def width_four(arms, width_one):
    costs, stats = {}, {}
    for arm, group in arms.items():
        ranks, sources = Counter(), Counter()
        root_matches, used_later, repeated = 0, 0, 0
        repeat_seconds, durations = 0., []
        costs[arm] = {}
        for key, (run, _, _) in group.items():
            root_matches += run["menus"][0]["draws"][0]["text"] == width_one[arm][key][0]["menus"][0]["draws"][0]["text"]
            sources.update(committed_sources(run))
            accepted = Counter(str(a.get("rank", a["source"])) for menu in run["menus"]
                               if menu["mode"] == "native_first" for a in menu["attempts"] if a.get("accepted"))
            ranks.update(accepted)
            used_later += any(accepted[str(i)] for i in (2, 3, 4))
            calls = online_load_calls(run)
            seconds = sum(row["check_seconds"] for row in calls)
            durations.extend(row["check_seconds"] for row in calls)
            seen = set()
            for row in calls:
                if row["input_sha256"] in seen:
                    repeated += 1
                    repeat_seconds += row["check_seconds"]
                seen.add(row["input_sha256"])
            costs[arm][key] = dict(seconds=(run["seconds"], 1), decoder=(run["decoder_seconds"], 1),
                                   load_checker=(seconds, 1),
                                   residual=(run["seconds"] - run["decoder_seconds"] - seconds, 1))
        stats[arm] = dict(native_rank_accepts=ranks, committed_sources=sources,
                          runs_with_native_accept_rank_2_4=used_later, exact_first_root_vs_native_w1=root_matches,
                          load_calls=len(durations), mean_seconds_per_load_call=mean(durations),
                          median_seconds_per_load_call=median(durations),
                          p95_seconds_per_load_call=quantiles(durations, n=20)[-1],
                          calls_over_100ms=sum(s > .1 for s in durations), repeated_input_hashes=repeated,
                          repeat_check_seconds_total=repeat_seconds,
                          mean_seconds={key: mean(row[key][0] for row in costs[arm].values())
                                        for key in next(iter(costs[arm].values()))})
    deltas = paired(costs["best_dpop"], costs["base_ref"])
    base = costs["base_ref"]
    hotspots = []
    for key, row in costs["best_dpop"].items():
        hotspots.append(dict(case=arms["best_dpop"][key][2], seed=key[1],
                             load_checker_delta=row["load_checker"][0] - base[key]["load_checker"][0],
                             seconds_delta=row["seconds"][0] - base[key]["seconds"][0]))
    return dict(arms=stats, paired_costs=deltas,
                timing_pairs=sorted(hotspots, key=lambda row: -row["load_checker_delta"]))


def vqa_accounting(left, right):
    assert left.keys() == right.keys()
    bins = defaultdict(list)
    newly_passing = []
    for key, (run, visual, case) in left.items():
        control, other, other_case = right[key]
        assert case == other_case
        flags = visual["nominal"], other["nominal"]
        delta = visual["checked_vqa"] - other["checked_vqa"]
        bins[f"pass_{int(flags[0])}/{int(flags[1])}"].append(delta)
        if flags == (True, False):
            root = run["menus"][1]
            assert root["mode"] == "native_first" and not root["prefix"]
            accepted, = [a for a in root["attempts"] if a.get("accepted")]
            newly_passing.append(dict(case=case, seed=run["seed"], root_rank=accepted["rank"],
                                      depth=run["depth"], checked_vqa=visual["checked_vqa"]))
        if visual["nominal"] and run["depth"] < control["depth"] and run["stop"] == "candidate_pool_exhausted":
            bins["nonempty_pool_exhausted_shorter"].append(delta)
    return dict(groups={name: dict(n=len(ds), contribution=sum(ds) / len(left)) for name, ds in bins.items()},
                newly_passing=newly_passing)


def training_depths():
    groups = {}
    for split in ("train", "val"):
        counts = defaultdict(Counter)
        for row in jsonl(HARVEST / f"{split}_pairs.jsonl"):
            kind = "geometry" if row["bucket"] == "geom_floor_rescue" else "equilibrium"
            counts[kind][min(prefix_depth(row["prefix"]), 3)] += 1
        groups[split] = counts
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    native = load_regime("native_w1")
    narrow = load_regime("physbrick_w1")
    wide = load_regime("physbrick_w4")
    registered = read(EVAL / "results.json")["arms"]
    for regime, arms in (("native_w1", native), ("physbrick_w1", narrow), ("physbrick_w4", wide)):
        for arm, group in arms.items():
            counts = Counter()
            for run, _, _ in group.values():
                counts.update(first_proposals(run))
            original = registered[regime][arm]
            assert (counts["geometry"], counts["equilibrium"], counts["attempts"]) == (
                original["first_proposal_geom_pass"]["numerator"],
                original["first_proposal_eq_pass"]["numerator"],
                original["first_proposal_geom_pass"]["denominator"])
    save(args.out / "audit.json", dict(training_pairs_by_depth_0_1_2_3plus=training_depths(),
         native=native_comparison(native), wide=width_four(wide, native),
         quality_width_four=vqa_accounting(wide["best_dpop"], wide["base_ref"]),
         quality_width_one_vs_ref_width_four=vqa_accounting(narrow["best_dpop"], wide["base_ref"])))


if __name__ == "__main__":
    main()

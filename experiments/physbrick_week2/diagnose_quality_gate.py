"""Audit paired Week 2 DEV endpoints and replay unused native proposals at EOS."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from controller import Ledger, check_step, replay
from relations import score_action, support_relation
from stage23_eval import POLICIES, REGIMES, first_proposals, paired
from week2 import EVAL, LIMITS, fingerprint, read, recount


def load_arm(run, regime, arm):
    use_baseline = arm == "base_ref" and regime.endswith("w4")
    directory = run / ("stage20_base" if use_baseline else f"stage23_eval/{regime}")
    visual_arm = f"base_{regime}" if use_baseline else arm
    endpoints = {}
    for vis in read(directory / "visual/endpoints.json"):
        if vis["arm"] != visual_arm:
            continue
        path = Path(vis["endpoint"])
        assert path.is_relative_to(directory.resolve())
        assert fingerprint(path) == vis["endpoint_sha256"]
        row = read(path)
        recount(row)
        key = row["family"], row["seed"]
        assert key == (vis["family"], vis["seed"]) and key not in endpoints
        assert vis["nominal"] == (row["offline_audit"]["status"] == "PASS")
        assert vis["depth"] == row["depth"]
        endpoints[key] = row, vis, path.stem
    assert len(endpoints) == 100 and len({family for family, _ in endpoints}) == 50
    return endpoints


def committed_sources(row):
    sources = Counter()
    for event in row["trace"]:
        if event["committed"]:
            source = event["source"]
            steps = source.split("+")
            assert len(steps) == len(event["actions"]) - (source == "rotated_start"), event
            sources.update(steps)
    assert sources.total() == row["depth"]
    return sources


def summarize(arm):
    records = list(arm.values())
    first, sources = Counter(), Counter()
    visuals = {}
    for name in ("vqa", "siglip", "dino"):
        scores = [vis[name] for _, vis, _ in records if vis["nominal"] and vis[name] is not None]
        visuals[name] = dict(mean=mean(scores) if scores else None, n=len(scores))
    for row, _, _ in records:
        first.update(first_proposals(row))
        sources.update(committed_sources(row))
    return dict(
        n=len(records), stops=Counter(row["stop"] for row, _, _ in records),
        depth=mean(row["depth"] for row, _, _ in records),
        depth_counts=Counter(row["depth"] for row, _, _ in records),
        eos_depths=Counter(row["depth"] for row, _, _ in records if row["stop"] == "eos"),
        all_prefix_pass=sum(vis["nominal"] for _, vis, _ in records),
        checked_vqa=mean(vis["checked_vqa"] for _, vis, _ in records),
        visual_on_pass=visuals,
        first_proposals=first, committed_sources=sources,
    )


def pair_rows(treatment, base):
    assert treatment.keys() == base.keys()
    for key in sorted(treatment):
        left, lv, case = treatment[key]
        right, rv, baseline_case = base[key]
        assert case == baseline_case and left["caption"] == right["caption"]
        yield dict(case=case, family=key[0], seed=key[1],
                   dpo_pass=lv["nominal"], base_pass=rv["nominal"],
                   dpo_depth=left["depth"], base_depth=right["depth"],
                   dpo_stop=left["stop"], base_stop=right["stop"],
                   dpo_draws=left["draws"], dpo_placements=left["placements"],
                   dpo_checks=left["checks"], dpo_geometry_calls=left["geometry_calls"],
                   dpo_vqa=lv["checked_vqa"], base_vqa=rv["checked_vqa"],
                   delta=lv["checked_vqa"] - rv["checked_vqa"])


def decomposition(rows):
    bins = {}
    for row in rows:
        depth_delta = row["dpo_depth"] - row["base_depth"]
        depth = "shorter" if depth_delta < 0 else "longer" if depth_delta > 0 else "same"
        stability = f"{int(row['dpo_pass'])}/{int(row['base_pass'])}"
        stops = f"{row['dpo_stop']}/{row['base_stop']}"
        dpo_stop = row["dpo_stop"]
        if dpo_stop == "eos" and row["dpo_depth"] <= 4:
            dpo_stop = "eos_depth_1_to_4"
        for name, label in (("passes", stability), ("depth", depth), ("stops", stops),
                            ("passes_and_depth", f"{stability} {depth}"),
                            ("dpo_stop_and_depth", f"{dpo_stop} {depth}")):
            bins.setdefault(name, {}).setdefault(label, []).append(row["delta"])
    return {name: {label: dict(n=len(ds), delta_contribution=sum(ds) / len(rows))
                   for label, ds in groups.items()} for name, groups in bins.items()}


def paired_depth_and_eos(rows):
    groups = []
    for arm in ("dpo", "base"):
        group = {}
        for row in rows:
            depth = row[f"{arm}_depth"]
            early_eos = row[f"{arm}_stop"] == "eos" and depth <= 4
            group[row["family"], row["seed"]] = {"depth": (depth, 1), "early_eos": (int(early_eos), 1)}
        groups.append(group)
    return paired(*groups)


def audit_eos(arm):
    counters = ("placements", "checks", "geometry_calls", "draws")
    limits = {k: v for k, v in LIMITS.items() if k != "seconds"}
    results = []
    for (family, seed), (row, _, case) in sorted(arm.items()):
        if row["stop"] != "eos":
            continue
        menu = row["menus"][-1]
        assert menu["mode"] == "proposal_batch"
        assert menu["prefix"] == row["program"] and menu["draws"][0]["eos"]
        ledger = Ledger(float("inf"), **limits, **{k: row[k] for k in counters})
        rotation = np.array(row["rotation"])
        state, receipts = replay(row["program"], rotation)
        assert state is not None and len(receipts) == state.depth == row["depth"]
        placed = [line.partition(" ")[2] for line in state.text.splitlines() if "|" in line]
        relation = support_relation(row["caption"])
        attempts = []
        alternatives = [draw for draw in menu["draws"][1:] if not draw["eos"]]
        complete = [draw for draw in alternatives if draw["complete"]]
        for draw in complete:
            action = draw["text"]
            try:
                conflict = score_action(relation, action, placed) is False
            except (IndexError, ValueError):
                conflict = True
            if conflict:
                attempts.append(dict(action=action, verdict="required_host_conflict"))
            elif not ledger.available():
                attempts.append(dict(action=action, verdict="budget"))
            else:
                _, receipt = check_step(state, action, rotation, ledger)
                verdict = receipt.get("load", {}).get("status", receipt["geometry"])
                attempts.append(dict(action=action, verdict=verdict))
        results.append(dict(case=case, family=family, seed=seed, depth=state.depth,
                            has_relation=relation is not None, slate_width=len(menu["draws"]),
                            non_eos=len(alternatives), complete=len(complete),
                            placement_room=ledger.placement_limit - row["placements"],
                            check_room=ledger.check_limit - row["checks"],
                            draw_room=ledger.draw_limit - row["draws"], attempts=attempts))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run = EVAL.parent.resolve()
    original = read(EVAL / "results.json")
    results, all_pairs = {}, []
    for regime in REGIMES:
        arms = {arm: load_arm(run, regime, arm) for arm in POLICIES}
        groups = {arm: summarize(data) for arm, data in arms.items()}
        for arm, stats in groups.items():
            assert np.isclose(stats["checked_vqa"], original["arms"][regime][arm]["checked_vqa"]["mean"])
        rows = list(pair_rows(arms["physics_dpo_eq_only"], arms["base_ref"]))
        results[regime] = dict(arms=groups, paired=paired_depth_and_eos(rows), decomposition=decomposition(rows))
        all_pairs.extend(dict(regime=regime, **row) for row in rows)
        if regime == "physbrick_w4":
            results[regime]["eos_native_replay"] = {
                arm: audit_eos(arms[arm]) for arm in ("base_ref", "physics_dpo_eq_only")}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with (args.out / "pairs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_pairs[0]))
        writer.writeheader()
        writer.writerows(all_pairs)


if __name__ == "__main__":
    main()

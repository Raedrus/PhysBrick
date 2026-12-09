"""Extract audited identity-frame preferences and group-disjoint anchor rows."""
from collections import Counter, defaultdict

import bricknet

from attachments import digest, graphs
from checked_io import save
from qualify import identity
from stage11_enroll import Registry
from stage14_harvest_pilot import online_pairs
from week2 import (BASE, DEV, EXCLUSION, FIT_SOURCE, GT, HARVEST, IDENTITY, LIMITS, decision, endpoint_path, fingerprint,
                   jsonl, load_endpoint, read, save_rows, stable_boundary, tokenizer_only)

EQ = {"eq_within_batch", "eq_rescue_same_part", "eq_rescue_diff_part", "delayed_load"}
GEOM = "geom_floor_rescue"
GATE = dict(equilibrium_families=300, equilibrium_pairs=600, geometry_pairs=600)
ARM = "physbrick_expanded"


def split_families(families):
    ordered = sorted(families, key=lambda g: digest("physbrick-w2-val/" + g))
    train, val = set(ordered[150:]), set(ordered[:150])
    assert len(train) == 1350 and len(val) == 150 and not train & val
    return train, val


def verify_pair(pair):
    positive, negative = pair["positive"], pair["negative"]
    assert positive["geometry"] == "PASS" and positive["load"]["status"] == "PASS"
    assert negative.get("load", {}).get("status") != "UNKNOWN"
    if pair["bucket"] in EQ:
        assert negative["geometry"] == "PASS"
        assert (negative["load"]["status"], negative["load"]["reason"]) == ("FAIL", "equilibrium_infeasible")
    else:
        assert pair["bucket"] == GEOM
        assert negative["geometry"] in {"ground_plane_penetration", "colliding_placements"}


def yield_summary(rows):
    pairs, families = Counter(), defaultdict(set)
    for row in rows:
        pairs[row["bucket"]] += 1
        families[row["bucket"]].add(row["family"])
    return dict(
        equilibrium_families=len(set().union(*(families[b] for b in EQ))),
        equilibrium_pairs=sum(pairs[b] for b in EQ),
        geometry_pairs=pairs[GEOM],
        by_bucket={b: dict(pairs=pairs[b], families=len(families[b])) for b in sorted(EQ | {GEOM})},
    )


def main():
    assert read(GT / "gt_corpus_audit.json")["status"] == "PASS"
    assert read(HARVEST / "generation/complete.json")["runs"] == 3000
    if (HARVEST / "dataset_summary.json").is_file():
        raise FileExistsError(HARVEST / "dataset_summary.json")
    cases = read(BASE / "harvest_cohort.json")["cases"]
    families = {row["family"] for row in cases}
    train, val = split_families(families)
    excluded = set(read(EXCLUSION)["family_ids"])
    assert len(excluded) == 144
    assert {row["family"] for row in read(DEV)["cases"]} <= excluded
    assert not families & excluded
    eligible = set(read(FIT_SOURCE)["fit_families"])
    assert families <= eligible
    registry = Registry()
    tokenizer = tokenizer_only()
    rotated, data, seen = [], [], set()
    counts = Counter()
    statuses = Counter()
    longest = 0.
    overruns = []
    for i, case in enumerate(cases, 1):
        family, caption = case["family"], case["caption"]
        for seed in (0, 1):
            endpoint = endpoint_path(HARVEST / "generation", ARM, case, seed)
            run = load_endpoint(endpoint, case, seed)
            status = run["offline_audit"]["status"]
            statuses[status] += 1
            longest = max(longest, run["seconds"])
            if run["seconds"] > LIMITS["seconds"]:
                overruns.append(dict(case=case["id"], seed=seed, seconds=run["seconds"]))
            if run["stop"] == "eos":
                counts["eos_stops"] += 1
                if status == "PASS" and run["rotation"] == IDENTITY:
                    _, source = next(graphs([registry.rows[family]], registry.arrays))
                    if len(source.part_ids) == run["depth"]:
                        endpoint_graph = bricknet.parse_ldr(endpoint.with_suffix(".ldr").read_text())
                        counts["eos_identity_exact_reference"] += identity(source, endpoint_graph) is not None
            for pair in online_pairs(run):
                verify_pair(pair)
                counts["candidate_pairs"] += 1
                enriched = dict(pair, caption=caption, family=family, case=case["id"], seed=seed)
                if pair["rotation"] != IDENTITY:
                    counts["rotated_excluded"] += 1
                    rotated.append(enriched)
                    continue
                positive, negative = pair["positive"]["action"], pair["negative"]["action"]
                if positive == negative:
                    counts["identical_actions"] += 1
                    continue
                key = (family, pair["bucket"], pair["prefix"], positive, negative)
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(key)
                if not all(stable_boundary(tokenizer, pair["prefix"], action) for action in (positive, negative)):
                    counts["unstable_token_boundary"] += 1
                    continue
                data.append(enriched)
        if i % 200 == 0:
            print("PAIRS extracted", i, len(data), flush=True)
    counts["identity_kept"] = len(data)
    assert sum(statuses.values()) == 3000
    assert counts["candidate_pairs"] == sum(counts[k] for k in
        ("rotated_excluded", "identical_actions", "duplicates", "unstable_token_boundary", "identity_kept"))
    save_rows(HARVEST / "pairs_rotated_excluded.jsonl", rotated)
    gt = list(jsonl(GT / "gt_complete_rows.jsonl"))
    gt_families = {row["family"] for row in gt}
    assert gt_families <= eligible and not gt_families & excluded
    splits = dict(train=train, val=val)
    stats, written = {}, []
    for name, selection in splits.items():
        pairs = [row for row in data if row["family"] in selection]
        anchors = [row for row in gt if row["family"] in selection]
        pair_path = HARVEST / f"{name}_pairs.jsonl"
        anchor_path = HARVEST / f"{name}_gt_rows.jsonl"
        save_rows(pair_path, pairs)
        save_rows(anchor_path, anchors)
        written.extend([pair_path, anchor_path])
        stats[name] = dict(yield_summary(pairs), assigned_families=len(selection),
                           anchors=Counter(row["kind"] for row in anchors))
    gate = all(stats["train"][name] >= minimum for name, minimum in GATE.items())
    summary = dict(gate=gate, thresholds=GATE, counts=counts, runs=sum(statuses.values()),
                   outcomes=statuses, split=stats, m_ref=decision()["m_ref"],
                   time_budget=dict(configured_seconds=LIMITS["seconds"], max_observed_seconds=longest,
                                    runs_over_configured_seconds=overruns),
                   reserve_gt_families_outside_harvest_split=len(gt_families - families),
                   fingerprints={p.name: fingerprint(p) for p in written})
    save(HARVEST / "family_split.json", {name: sorted(families) for name, families in splits.items()})
    with (HARVEST / "REPORT.md").open("x") as stream:
        stream.write(
            "# Stage 2.1 · Identity-frame preferences\n\n"
            f"Recounted all {summary['runs']:,} TRAIN runs. {len(data):,} identity-frame pairs passed all filters "
            f"and {len(rotated):,} rotated-frame pairs were set aside for auditing. "
            f"{counts['eos_identity_exact_reference']} on-policy EOS stops passed identity replay and rigid "
            "reference matching. The verified source corpus supplies EOS labels.\n\n"
            f"The controller had a {LIMITS['seconds']}-second deadline. {len(overruns)} runs returned after it. "
            f"The longest took {longest:.2f} seconds. The controller checks time between operations.\n\n"
            "| TRAIN gate measure | Minimum | Observed |\n|---|---:|---:|\n"
            + "".join(f"| {k} | {v:,} | {stats['train'][k]:,} |\n" for k, v in GATE.items())
            + f"\nThe Stage 2.1 gate {'passed' if gate else 'failed'}.\n"
        )
    save(HARVEST / "dataset_summary.json", summary)
    print("Stage 2.1", gate, stats, flush=True)
    if not gate:
        raise SystemExit("Stage 2.1 gate failed. Training is blocked.")


if __name__ == "__main__":
    main()

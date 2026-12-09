"""Measure physics preference yield for 160 registered TRAIN families."""
import argparse
from collections import Counter, defaultdict

import bricknet

from attachments import digest, graphs
from checked_io import save
from prepare_stage15 import InventoryIndex
from procedure_model import steps
from qualify import identity
from stage11_enroll import OUT, Registry, captions_for, read
from stage12_run import generate_all, setup
from stage13_attachments import DEST, PROFILES, TABLE
from stage13_run import STAGE as COLLISION_STAGE, arm_settings

STAGE = OUT / "stage14_yield"
BUCKETS = ("eq_within_batch", "eq_rescue_same_part", "eq_rescue_diff_part",
           "geom_floor_rescue", "delayed_load", "eos_complete")
EQUILIBRIUM = frozenset(BUCKETS[:3])
TIGHT = frozenset(BUCKETS[:2])


def enroll():
    registry = Registry()
    fit = read(DEST / "fit_audit.json")["fit_families"]
    ordered = sorted(fit, key=lambda g: digest("physbrick-w1-harvest/" + g))
    unique = InventoryIndex()
    selected = []
    for family in ordered:
        assert registry.rows[family]["development_split"] == "TRAIN"
        if not registry.full(family) or unique.near(registry.inventory(family)):
            continue
        selected.append(family)
        unique.add(registry.inventory(family))
        if len(selected) == 160:
            break
    assert len(selected) == 160
    captions = captions_for(registry, selected)
    cases = [dict(id=f"T{i:03}", family=g, caption=captions[g], source=registry.rows[g]["raw_source_id"])
             for i, g in enumerate(selected, 1)]
    STAGE.mkdir(parents=True, exist_ok=False)
    path = STAGE / "train_cohort.json"
    save(path, dict(cases=cases, mutually_deduplicated_at_jaccard=.8, enrollment_pool="expanded table fit"))
    return path


def eq_fail(row):
    return (row.get("geometry") == "PASS" and row.get("load", {}).get("status") == "FAIL"
            and row["load"].get("reason") == "equilibrium_infeasible")


def geometry_failure(row):
    return row.get("geometry") in {"ground_plane_penetration", "colliding_placements"}


def declaration(action):
    return action.splitlines()[0]


def online_pairs(run):
    actions = list(steps(run["program"]))
    installed = {"".join(actions[:i]): a for i, a in enumerate(actions)}
    root_probes = [m for m in run["menus"] if m["mode"] == "root_frame"]
    rotated = any(t["source"] == "rotated_start" and t["committed"] for t in run["trace"])
    for menu in run["menus"]:
        if menu["mode"] != "native_first":
            continue
        prefix = menu["prefix"]
        committed = installed.get(prefix)
        if committed is None:
            continue
        accepted = next((r for r in menu["attempts"] if r.get("accepted") and r["action"] == committed), None)
        rotated_choice = False
        if accepted is None and rotated and len(list(steps(prefix))) == 1:
            accepted = next((dict(r, source="rotated_start", angle=probe["angle"]) for probe in root_probes
                             for r in probe["attempts"] if r.get("accepted") and r["action"] == committed), None)
            rotated_choice = accepted is not None
        if accepted is None or accepted.get("load", {}).get("status") != "PASS":
            continue
        for negative in menu["attempts"]:
            if negative is accepted:
                break
            if negative.get("source") != "native":
                continue
            buckets = []
            if eq_fail(negative) and not rotated_choice:
                if accepted["source"] == "native":
                    buckets.append("eq_within_batch")
                elif accepted["source"] == "catalogue_rescue":
                    same = declaration(committed) == declaration(negative["action"])
                    buckets.append("eq_rescue_same_part" if same else "eq_rescue_diff_part")
                if len(list(steps(prefix))) == 1:
                    buckets.append("delayed_load")
            if geometry_failure(negative):
                buckets.append("geom_floor_rescue")
            for bucket in buckets:
                yield dict(bucket=bucket, prefix=prefix, positive=accepted, negative=negative,
                           rotation=run["rotation"], source="online")


def collect():
    registry = Registry()
    rows = read(STAGE / "train_cohort.json")["cases"]
    sources = {row["group_id"]: graph for row, graph in graphs(
        [registry.rows[r["family"]] for r in rows], registry.arrays)}
    folder = STAGE / "generation/memory_pilot/physbrick_expanded"
    pairs, eos, outcomes = [], [], Counter(PASS=0, FAIL=0, UNKNOWN=0, EMPTY=0)
    attempt_verdicts = Counter(PASS=0, FAIL=0, UNKNOWN=0)
    for path in sorted(folder.glob("*/*.json")):
        run = read(path)
        meta = dict(family=run["family"], seed=run["seed"], case=path.stem, caption=run["caption"],
                    endpoint=str(path))
        outcomes[run["offline_audit"]["status"]] += 1
        checked = []
        for menu in run["menus"]:
            if menu["mode"] in {"native_first", "root_frame"}:
                checked.extend(menu["attempts"])
            if menu["mode"] == "root_frame":
                checked.append(menu["root"])
        checked.extend(step for offer in run["trace"] for step in offer["steps"] if not step.get("reused_check"))
        statuses = [step["load"]["status"] for step in checked if "load" in step]
        assert len(statuses) == run["checks"]
        attempt_verdicts.update(statuses)
        deduplicated = {}
        for pair in online_pairs(run):
            key = (pair["bucket"], pair["prefix"], pair["positive"]["action"], pair["negative"]["action"])
            deduplicated.setdefault(key, dict(meta, **pair))
        pairs.extend(deduplicated.values())
        if run["stop"] != "eos" or run["offline_audit"]["status"] != "PASS":
            continue
        source = sources[run["family"]]
        endpoint = bricknet.parse_ldr(path.with_suffix(".ldr").read_text())
        exact = len(source.part_ids) == run["depth"] and identity(source, endpoint) is not None
        eos.append(dict(meta, depth=run["depth"], reference_parts=len(source.part_ids),
                        exact_reference=exact, program=run["program"], rotation=run["rotation"]))
    assert sum(outcomes.values()) == 320 and not (outcomes["FAIL"] or outcomes["UNKNOWN"])
    save(STAGE / "eos_candidates.json", dict(candidates=eos))
    return pairs, eos, outcomes, attempt_verdicts


def summary(pairs):
    counts = Counter()
    categories = defaultdict(set)
    for pair in pairs:
        bucket = pair["bucket"]
        counts[bucket] += 1
        categories[bucket].add(pair["family"])
    total = set().union(*(categories[k] for k in EQUILIBRIUM))
    tight = set().union(*(categories[k] for k in TIGHT))
    return (dict(by_bucket={k: dict(pairs=counts[k], families=len(categories[k])) for k in BUCKETS},
                 equilibrium_families=len(total), tight_equilibrium_families=len(tight),
                 scale_up_gate=len(total) >= 25 and len(tight) >= 10), counts)


def report():
    import json

    pairs, eos, outcomes, attempt_verdicts = collect()
    reviews_path = STAGE / "eos_reviews.json"
    reviews = read(reviews_path) if reviews_path.is_file() else {}
    for row in eos:
        key = f"{row['case']}/{row['seed']}"
        review = reviews.get(key)
        if row["exact_reference"] or (review and review["judgment"] == "complete"):
            pairs.append(dict(row, bucket="eos_complete", source="online", review=review))
    stats, _ = summary(pairs)
    offline = dict(calls=0, seconds=0., pairs=0)
    if not stats["scale_up_gate"]:
        from stage14_counterfactuals import mine
        extra, offline = mine(read(DEST / "fit_audit.json")["fit_families"])
        pairs.extend(extra)
    unresolved = sum(not r["exact_reference"] and f"{r['case']}/{r['seed']}" not in reviews for r in eos)
    sample = defaultdict(list)
    for pair in pairs:
        sample[pair["bucket"]].append(pair)
    with (STAGE / "pairs_sample.jsonl").open("x") as out:
        for bucket in BUCKETS:
            def sample_order(row):
                identity = (row["family"], row.get("seed"), row.get("prefix"), row.get("source"),
                            row.get("positive", {}).get("action"), row.get("negative", {}).get("action"))
                return digest(str(identity))

            for pair in sorted(sample[bucket], key=sample_order)[:100]:
                out.write(json.dumps(pair, allow_nan=False) + "\n")
    exit_gate = stats["scale_up_gate"] and read(COLLISION_STAGE / "results.json")["stage13_exit_gate"]
    augmented, _ = summary(pairs)
    save(STAGE / "yield_summary.json", dict(stats, outcomes=outcomes, scheduled=320,
         families=160, online_load_verdicts=attempt_verdicts, offline_harvest=offline,
         augmented_by_bucket=augmented["by_bucket"],
         eos_candidates=len(eos), eos_unresolved=unresolved, week2_exit_gate=exit_gate))
    table = ["| Bucket | Distinct families | Pairs |", "|---|---:|---:|"]
    for name, row in stats["by_bucket"].items():
        table.append(f"| {name} | {row['families']} | {row['pairs']} |")
    body = [
        "# Stage 1.4 · Physics preference yield",
        f"Ran 320 scheduled builds across 160 TRAIN families. Independent replay recorded "
        f"{outcomes['PASS']} nonempty PASS and {outcomes['EMPTY']} empty builds. "
        f"The online checker recorded {attempt_verdicts['UNKNOWN']} UNKNOWN attempts across "
        f"{attempt_verdicts.total()} load checks. None contributed a negative preference label.",
        "\n".join(table),
        f"{stats['equilibrium_families']} distinct families supplied one of the three equilibrium categories. "
        f"{stats['tight_equilibrium_families']} supplied a within-batch or same-part rescue contrast. "
        f"The 25-family and 10-family gate {'passed' if stats['scale_up_gate'] else 'failed'}.",
        f"{len(eos)} runs stopped on EOS and independently passed replay. "
        f"{unresolved} EOS candidates await caption review. Only exact registered reconstructions and explicitly "
        "reviewed complete assemblies receive EOS positives.",
        f"Offline harvest evaluated {offline['calls']} candidates in {offline['seconds']:.2f} seconds "
        f"and produced {offline['pairs']} fixed-continuation pairs. This cost is outside the online yield.",
        f"The Week 2 exit gate {'passed' if exit_gate else 'failed'}.",
    ]
    (STAGE / "REPORT.md").write_text("\n\n".join(body) + "\n")
    print(body[3], body[-1], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-review", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        if not (STAGE / "REPORT.md").exists():
            report()
        return
    arms = arm_settings(read(COLLISION_STAGE / "results.json")["root_select"])
    del arms["collision_only"]
    cohort = STAGE / "train_cohort.json" if args.resume else enroll()
    root = STAGE / "generation"
    setup(root, cohort, TABLE, PROFILES, arms, resume=args.resume, full_slates=True)
    generate_all(root, TABLE, PROFILES, arms, full_slates=True)
    if args.prepare_review:
        pairs, eos, outcomes, attempt_verdicts = collect()
        print(summary(pairs)[0], len(eos), outcomes, attempt_verdicts, flush=True)
    else:
        report()


if __name__ == "__main__":
    main()

"""Compare archived same-continuation branches using the current step-1 checker."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from checked_io import save
from controller import replay
from e2brick_plus.decisions import graph_from_payload
from e2brick_plus.thesis_physics import check
from procedure_model import steps

BASE = Path("outputs/thesis_physics")
OUT = BASE / "physbrick_week1_20261208/stage10_margin"
FIXED = Path("sidequest/20261201-fixed-fitting-contrasts/traces.json")
SUPPLIED = (
    BASE / "briconstrain_20261207/supplied/fresh",
    BASE / "briconstrain_followup_20261207/supplied/fresh",
)


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=512)
def measure(payload):
    verdict = check(graph_from_payload(json.loads(payload)))
    physics = verdict.get("physics", {})
    value = physics.get("minimum_capacity_multiplier", physics.get("connector_load", {}).get(
        "minimum_capacity_multiplier"))
    return dict(step1_replayed=verdict["status"], multiplier=value if verdict["status"] == "PASS" else None,
                input_sha256=verdict.get("input_sha256"))


def branch_status(status):
    if status in {"PASS", "UNKNOWN"}:
        return status
    if status in {"FAIL", "STATIC_FAIL", "COLLISION_FAIL", "UNREALIZED"}:
        return "FAIL"
    raise ValueError(f"Unexpected archived branch status {status!r}")


def fixed_branches(path):
    import bricknet
    from dataclasses import replace
    from e2brick_plus.decisions import graph_payload

    for case in read(path)["cases"]:
        base = graph_from_payload(case["prefix"])
        by_target = defaultdict(dict)
        for event in case["events"]:
            for name in ("passing", "failing"):
                row, rec = event[name], event[name + "_receipt"]
                if rec["first"][0] != "PASS":
                    continue
                pose = np.array(row["sw"])
                made = replace(base, part_ids=base.part_ids + (row["p"],),
                               colors=base.colors + (row["c"],),
                               transforms=np.concatenate((base.transforms, pose[None])))
                decoded = bricknet.parse_ldr(bricknet.graph_to_ldr(made))
                assert decoded.part_ids == made.part_ids and decoded.colors == made.colors
                assert np.allclose(decoded.transforms, made.transforms, atol=1e-6, rtol=0)
                payload = json.dumps(graph_payload(replace(decoded, transforms=made.transforms)))
                target = (row["f"], row["fc"], *np.rint(np.ravel(row["fw"]) * 1e5).astype(int))
                support = (row["p"], row["c"], *np.rint(pose.ravel() * 1e5).astype(int))
                status = rec.get("second", ["UNKNOWN"])[0]
                values = dict(id=len(by_target[target]), step2_archived=status,
                              step2=branch_status(status), **measure(payload))
                prior = by_target[target].setdefault(support, values)
                assert prior["step2"] == values["step2"]
        for branches in by_target.values():
            yield case["family"], list(branches.values())


def supplied_branches(folder):
    for path in sorted(folder.glob("*/geometry_load_replay.json")):
        archive = read(path)["nominal"]
        source = read(path.with_name("input.json"))
        branches = []
        for branch in archive["branches"]:
            receipts = branch["receipts"]
            if receipts[0]["status"] != "PASS":
                continue
            status = receipts[1]["status"] if len(receipts) >= 2 else "UNKNOWN"
            branches.append(dict(id=branch["index"], step2_archived=status, step2=branch_status(status),
                                 **measure(json.dumps(receipts[0]["endpoint"]))))
        yield source["plan"]["family"], branches


def summarize(targets):
    families = {}
    for source, family, branches in targets:
        counts = Counter(win=0, loss=0, tie=0, unknown=0)
        pairs = []
        for left, right in combinations(branches, 2):
            if left["step2"] == right["step2"] != "UNKNOWN":
                continue
            if "UNKNOWN" in {left["step2"], right["step2"]}:
                outcome = "unknown"
            else:
                if left["step2"] == "FAIL":
                    left, right = right, left
                a, b = left["multiplier"], right["multiplier"]
                if a is None or b is None:
                    outcome = "unknown"
                else:
                    outcome = "win" if a < b - 1e-9 else "loss" if a > b + 1e-9 else "tie"
            pairs.append(dict(left=left["id"], right=right["id"], result=outcome))
            counts[outcome] += 1
        statuses = {b["step2"] for b in branches}
        row = families.setdefault(family, dict(counts=Counter(win=0, loss=0, tie=0, unknown=0),
                                               informative=False, targets=[]))
        row["informative"] |= {"PASS", "FAIL"} <= statuses
        row["counts"].update(counts)
        row["targets"].append(dict(source=source, branches=branches, pairs=pairs, counts=counts))
    return families


def calibration():
    path = BASE / "catalogue_step1_20261208/study/memory_pilot/catalogue/0/D01.json"
    record = read(path)
    _, receipts = replay("".join(list(steps(record["program"]))[:2]), record["rotation"])
    hashes = [r["load"]["input_sha256"] for r in receipts]
    assert hashes == [r["load"]["input_sha256"] for r in record["replay"][:2]]
    values = [r["load"]["minimum_capacity_multiplier"] for r in receipts]
    assert len(values) == 2 and values[0] == 0 and round(values[1], 7) == 0.0005886
    return dict(path=str(path), multipliers=values, input_sha256=hashes)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    required = [FIXED, *SUPPLIED]
    missing = [str(p) for p in required if not p.exists() or (p.is_dir() and
               not any(p.glob("*/geometry_load_replay.json")))]
    targets = []
    if FIXED.is_file():
        targets.extend((str(FIXED), family, branches) for family, branches in fixed_branches(FIXED))
    for folder in SUPPLIED:
        targets.extend((str(folder), family, branches) for family, branches in supplied_branches(folder))
    families = summarize(targets)
    informative = [r["counts"] for r in families.values() if r["informative"]]
    total = sum((r["counts"] for r in families.values()), Counter())
    means = {key: sum(c[key] / sum(c.values()) for c in informative) / len(informative)
             if informative else None for key in ("win", "loss", "tie", "unknown")}
    gate = len(informative) >= 8 and means["win"] - means["loss"] > .10
    result = dict(calibration=calibration(), missing=missing, families=families,
                  informative_families=len(informative), totals=total, family_mean_rates=means,
                  enable_online_margin=gate)
    OUT.mkdir(parents=True)
    save(OUT / "results.json", result)
    table = ["| Family | Informative | Wins | Losses | Ties | Unknown |",
             "|---|---|---:|---:|---:|---:|"]
    for family, row in families.items():
        counts = " | ".join(str(row["counts"][k]) for k in ("win", "loss", "tie", "unknown"))
        table.append(f"| `{family[:12]}` | {'yes' if row['informative'] else 'no'} | {counts} |")
    report = [
        "# Stage 1.0 · Archived margin check",
        f"{len(informative)}/{len(families)} families had passing and failing archived outcomes "
        "for the same continuation. Comparisons retain observed realization or geometry failures as "
        "failed continuations and retain UNKNOWN in the denominator.",
        f"Across all families: {total['win']} wins, {total['loss']} losses, {total['tie']} ties "
        f"and {total['unknown']} unknown comparisons. Informative-family mean rates: "
        + ", ".join(f"{k} {v:.1%}" if v is not None else f"{k} unavailable" for k, v in means.items()) + ".",
        f"Online margin gate: {'passed' if gate else 'failed'}. D01/0 reproduced both load-input hashes "
        "and multipliers 0 and 0.0005886 (rounded).",
        "Missing inputs: " + (", ".join(missing) if missing else "none") + ".",
        "\n".join(table),
    ]
    (OUT / "REPORT.md").write_text("\n\n".join(report) + "\n")
    print(report[1], report[2], report[3], flush=True)


if __name__ == "__main__":
    main()

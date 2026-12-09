"""Reproduce the Stage 2.3c gate diagnosis from archived reserve and DEV endpoints."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


ARCHIVE = Path("outputs/thesis_physics/physbrick_startup_width_20261209")
PANELS = {"reserve": ("stage_reserve", 60), "dev": ("stage_dev_eval", 50)}
WIDE, REDUCED = "physbrick_w4", "physbrick_w4r2"
BASE, MIXED = "base_ref", "dpop_mixed_mid"
COSTS = ("draws", "placements", "checks", "seconds")
CONTRASTS = {
    "wide_policy": ((WIDE, MIXED), (WIDE, BASE)),
    "mixed_width": ((REDUCED, MIXED), (WIDE, MIXED)),
    "reference_width": ((REDUCED, BASE), (WIDE, BASE)),
    "reduced_policy": ((REDUCED, MIXED), (REDUCED, BASE)),
    "route_a": ((REDUCED, MIXED), (WIDE, BASE)),
}


def read(path):
    return json.loads(path.read_text())


def load_panel(root, family_count, summary):
    arms = {}
    for width in (WIDE, REDUCED):
        rows = read(root / width / "visual/endpoints.json")
        for arm in (BASE, MIXED):
            paired = {}
            for row in rows:
                if row["arm"] != arm:
                    continue
                path = Path(row["endpoint"])
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Endpoint lies outside its archived panel: {path}")
                source = path.read_bytes()
                assert hashlib.sha256(source).hexdigest() == row["endpoint_sha256"], path
                trace = json.loads(source)
                for field in ("arm", "family", "seed", "caption", "depth"):
                    assert row[field] == trace[field], (path, field)
                key = row["family"], row["seed"]
                assert key not in paired
                paired[key] = row | {"trace": trace, "case": path.stem}
            assert len(paired) == 2 * family_count
            assert all({(family, 0), (family, 1)} <= paired.keys() for family, _ in paired)
            expected = summary[width][arm]
            assert np.isclose(mean(row["checked_vqa"] for row in paired.values()), expected["checked_vqa"]["mean"])
            assert np.isclose(mean(row["nominal"] for row in paired.values()), expected["all_prefix_pass"]["mean"])
            arms[width, arm] = paired
    return arms


def describe(rows):
    qualified = [row for row in rows.values() if row["nominal"]]
    return dict(
        qualified=len(qualified),
        checked_vqa=mean(row["checked_vqa"] for row in rows.values()),
        vqa_given_qualified=mean(row["checked_vqa"] for row in qualified),
        depth=mean(row["depth"] for row in rows.values()),
        second_piece=sum(row["depth"] >= 2 for row in rows.values()),
        stops=Counter(row["trace"]["stop"] for row in rows.values()),
    )


def root_batch(trace):
    return next(menu["draws"] for menu in trace["menus"] if menu["mode"] == "proposal_batch" and not menu["prefix"])


def contrast(left, right):
    assert left.keys() == right.keys()
    strata = defaultdict(list)
    shorter_by_stop = defaultdict(list)
    families = defaultdict(list)
    same_batches, same_parts, same_frames, identical = 0, 0, 0, 0
    example_rows = []
    for key in sorted(left):
        a, b = left[key], right[key]
        assert a["caption"] == b["caption"] and a["case"] == b["case"]
        delta = a["checked_vqa"] - b["checked_vqa"]
        families[key[0]].append(delta)
        same_batches += root_batch(a["trace"]) == root_batch(b["trace"])
        a_program, b_program = (row["trace"]["program"].splitlines() for row in (a, b))
        same_root = a_program[:1] == b_program[:1]
        same_parts += same_root
        same_frames += same_root and a["trace"]["rotation"] == b["trace"]["rotation"]
        identical += a["image"] == b["image"]
        depth_delta = a["depth"] - b["depth"]
        if a["nominal"] and b["nominal"]:
            group = "both_pass_" + ("longer" if depth_delta > 0 else "shorter" if depth_delta < 0 else "same_depth")
        elif a["nominal"]:
            group = "left_pass_only"
        elif b["nominal"]:
            group = "right_pass_only"
        else:
            group = "neither_pass"
        strata[group].append((a, b))
        if group == "both_pass_shorter":
            shorter_by_stop[a["trace"]["stop"]].append(delta)
        example_rows.append(dict(case=a["case"], seed=key[1], stratum=group, vqa_delta=delta,
                                 left_path=a["endpoint"], right_path=b["endpoint"]))
    n = len(left)
    paired = np.array([mean(values) for values in families.values()])
    bootstrap = np.random.default_rng(1208).choice(paired, (10_000, len(paired)), replace=True).mean(axis=1)
    groups = {}
    for name, pairs in sorted(strata.items()):
        total = sum(a["checked_vqa"] - b["checked_vqa"] for a, b in pairs)
        groups[name] = dict(runs=len(pairs), contribution=total / n, mean_vqa_delta=total / len(pairs),
                            mean_depth_delta=mean(a["depth"] - b["depth"] for a, b in pairs))
        if name.startswith("both_pass_"):
            for metric in ("siglip", "dino"):
                deltas = [a[metric] - b[metric] for a, b in pairs if a[metric] is not None and b[metric] is not None]
                groups[name][metric] = {"runs": len(deltas), "mean_delta": mean(deltas) if deltas else None}
    result = dict(delta=float(paired.mean()), interval=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                  runs=n, strata=groups, shorter_by_stop={stop: dict(runs=len(values), contribution=sum(values) / n)
                                                        for stop, values in sorted(shorter_by_stop.items())},
                  identical_root_batches=same_batches, same_ending_root_part=same_parts,
                  same_ending_root_and_rotation=same_frames, identical_image_keys=identical)
    assert np.isclose(sum(row["contribution"] for row in result["strata"].values()), result["delta"])
    return result, paired, example_rows


def point_route_a(arms, native):
    wide = arms[WIDE][BASE]
    eligible = {}
    for width, policies in arms.items():
        if width == WIDE:
            continue
        for policy, row in policies.items():
            if policy == BASE:
                continue
            stability_rows = [(native[policy], native[BASE])]
            stability_rows.extend((arms[r][policy], arms[r][BASE]) for r in (width, WIDE))
            qualified = all(a["all_prefix_pass"]["mean"] >= b["all_prefix_pass"]["mean"] - .02
                            and a["offline_replay_failure"]["numerator"] == 0 for a, b in stability_rows)
            vqa = row["checked_vqa"]["mean"]
            if (qualified and vqa >= wide["checked_vqa"]["mean"] - .01
                    and vqa > policies[BASE]["checked_vqa"]["mean"]
                    and all(row[k]["mean"] < wide[k]["mean"] for k in COSTS)):
                eligible[f"{policy} {width}"] = vqa
    return eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report, paired, families = {}, {}, {}
    for panel, (folder, n) in PANELS.items():
        root = ARCHIVE / folder
        summary = read(root / "results.json")
        arms = load_panel(root, n, summary["arms"])
        families[panel] = {family for family, _ in arms[WIDE, BASE]}
        report[panel] = {"arms": {" ".join(arm): describe(rows) for arm, rows in arms.items()}, "contrasts": {}}
        for name, (a, b) in CONTRASTS.items():
            result, paired[panel, name], examples = contrast(arms[a], arms[b])
            if panel == "dev" and name in {"wide_policy", "mixed_width"}:
                examples = sorted(examples, key=lambda row: row["vqa_delta"])
                result["equal_depth_losses"] = [row for row in examples if row["stratum"] == "both_pass_same_depth"
                                                and row["vqa_delta"] < 0][:5]
            report[panel]["contrasts"][name] = result
        if panel == "reserve":
            report[panel]["point_route_a_pairs"] = point_route_a(summary["arms"], summary["native_w1"])
    assert not families["reserve"] & families["dev"]
    rng = np.random.default_rng(20261209)
    report["dev_minus_reserve"] = {}
    for name in CONTRASTS:
        dev, reserve = (paired[panel, name] for panel in ("dev", "reserve"))
        dev_boot, reserve_boot = (rng.choice(x, (10_000, len(x)), replace=True).mean(axis=1) for x in (dev, reserve))
        report["dev_minus_reserve"][name] = dict(delta=float(dev.mean() - reserve.mean()),
                                                 interval=np.percentile(dev_boot - reserve_boot, [2.5, 97.5]).tolist())
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()

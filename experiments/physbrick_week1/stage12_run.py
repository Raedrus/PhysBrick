"""Run and score the paired Week 1 root-frame experiment."""
import argparse
from collections import Counter, defaultdict
import gc
from hashlib import sha256
from pathlib import Path
from time import monotonic

import bricknet
import numpy as np
import torch
from peft import PeftModel

from checked_io import save
from common import decoder
from controller import generate, replay
from generate import policy_for
from joint_coverage import JointMenus
from stage11_enroll import BASE, ORIGINAL, OUT, read
from visual_inputs import prepare
from visual_scores import MODELS, score

FOLLOWUP = BASE / "briconstrain_followup_20261207"
ADAPTER = ORIGINAL / "adapters/ordinary/adapter"
DEV = OUT / "cohort/dev_cohort.json"
STAGE = OUT / "stage12_root"
ARMS = {"native": (False, False, True), "catalogue_fixed": (True, False, True),
        "catalogue_root": (True, True, True)}
LIMITS = dict(depth_limit=12, placement_limit=48, check_limit=48, draw_limit=48,
              geometry_limit=512, seconds=120)
METRICS = ("second_piece", "checked_parts", "all_prefix_pass", "checked_vqa", "vqa", "siglip",
           "dino", "vqa_available", "siglip_available", "dino_available",
           "placements", "checks", "draws", "geometry_calls", "seconds")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(root, cohort, table, profiles, arms, *, resume=False, separate_screening=False, full_slates=False):
    config = dict(inputs={str(p): fingerprint(p) for p in
                          [cohort, table, profiles, ADAPTER / "adapter_model.safetensors"]},
                  arms={name: list(settings) for name, settings in arms.items()}, limits=LIMITS,
                  seeds=[0, 1])
    if full_slates:
        config["full_slates"] = True
        config["arm_order"] = "rotate_per_family_seed"
    if separate_screening:
        config["separate_screening"] = True
    if resume:
        assert read(root / "registration.json") == config
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "registration.json", config)
        save(root / "dev_cohort.json", read(cohort))


def recount(record):
    placements, checks, draws, geometry = 0, 0, 0, 0
    separate = record.get("separate_screening", False)

    def check(receipt, *, prepared=False):
        nonlocal placements, checks, geometry
        if "geometry" in receipt and not receipt.get("reused_check"):
            placements += not prepared or separate
            geometry += not prepared
            checks += "load" in receipt

    for row in record["menus"]:
        if row["mode"] == "proposal_batch":
            draws += len(row["draws"])
        if row["mode"] == "native_first":
            for receipt in row["attempts"]:
                check(receipt, prepared=receipt.get("source") == "catalogue_rescue")
        if row["mode"] == "root_frame":
            check(row["root"])
            for receipt in row["attempts"]:
                check(receipt)
        geometry += row.get("screened", 0)
        if not separate:
            placements += row.get("screened", 0)
    for event in record["trace"]:
        for receipt in event["steps"]:
            check(receipt)
    assert (placements, checks, draws, geometry) == tuple(
        record[key] for key in ("placements", "checks", "draws", "geometry_calls"))
    assert sum(row["mode"] == "proposal_batch" for row in record["menus"]) == record["model_calls"]
    assert record["depth"] <= LIMITS["depth_limit"]
    assert placements <= LIMITS["placement_limit"] and checks <= LIMITS["check_limit"]
    assert draws <= LIMITS["draw_limit"] and record["geometry_calls"] <= LIMITS["geometry_limit"]


def certify(path, state, result, mechanics):
    audit_start = monotonic()
    verified, receipts = replay(result["program"], result["rotation"], mechanics=True)
    depth = result["depth"]
    first = receipts[-1] if verified is None else None
    if first is None:
        status = "PASS" if depth else "EMPTY"
    else:
        status = first.get("load", {}).get("status", "FAIL")
    result["offline_audit"] = dict(status=status, depth_checked=len(receipts),
                                   first_failing_depth=len(receipts) if first else None,
                                   reason=first.get("load", {}).get("reason", first["geometry"]) if first else None,
                                   geometry_calls=len(receipts), checks=sum("load" in r for r in receipts),
                                   seconds=monotonic() - audit_start)
    if mechanics or verified is not None:
        if verified is None or verified.depth != depth:
            raise RuntimeError(f"Independent mechanics replay rejected {path}")
        geometry = verified
    else:
        start = monotonic()
        geometry, geometry_receipts = replay(result["program"], result["rotation"], mechanics=False)
        result["offline_geometry"] = dict(calls=len(geometry_receipts), seconds=monotonic() - start)
        if geometry is None or geometry.depth != depth:
            raise RuntimeError(f"Independent geometry replay rejected {path}")
    result["replay"] = receipts + [dict(geometry="NOT_RUN", accepted=False,
                                       reason="after_first_replay_failure") for _ in range(depth - len(receipts))]
    path.parent.mkdir(parents=True, exist_ok=True)
    if depth:
        cad = bricknet.graph_to_ldr(state.graph)
        if bricknet.graph_to_ldr(geometry.graph) != cad:
            raise RuntimeError(f"Replay CAD mismatch at {path}")
        path.with_suffix(".ldr").write_text(cad)
    save(path, result)


def generate_all(root, table_path, profiles_path, arms, *, separate_screening=False, full_slates=False):
    cases = read(root / "dev_cohort.json")["cases"]
    work = []
    arm_names = list(arms)
    for i, row in enumerate(cases):
        for seed in (0, 1):
            offset = (2 * i + seed) % len(arm_names) if full_slates else 0
            for arm in arm_names[offset:] + arm_names[:offset]:
                path = root / "memory_pilot" / arm / str(seed) / (row["id"] + ".json")
                if not path.exists():
                    work.append((row, seed, arm, arms[arm], path))
    if not work:
        return
    table = read(table_path)
    pair_menu = JointMenus(read(profiles_path)).get
    adapter = fingerprint(ADAPTER / "adapter_model.safetensors")
    model, tokenizer = decoder()
    model = PeftModel.from_pretrained(model, ADAPTER, local_files_only=True).merge_and_unload().eval()
    for row, seed, arm, (native_first, root_select, mechanics), path in work:
        caption = row["caption"]
        draft, menu, pending = policy_for(model, tokenizer, "catalogue" if native_first else "native",
                                          table, {}, seed, pair_menu=pair_menu, native_first=native_first)
        state, result = generate(caption, draft, policy=menu, seed=seed, mechanics=mechanics,
                                 root_select=root_select, pending_requirement=pending,
                                 record_draws=True, separate_screening=separate_screening,
                                 full_slates=full_slates, **LIMITS)
        result.update(caption=caption, family=row["family"], seed=seed, adapter=adapter,
                      arm=arm, root_select=root_select, mechanics_online=mechanics)
        recount(result)
        if not mechanics:
            assert result["checks"] == 0
        certify(path, state, result, mechanics)
        print(root.name, row["id"], seed, arm, result["depth"], result["stop"],
              round(result["seconds"], 2), flush=True)
    del draft, menu, model
    gc.collect()
    torch.cuda.empty_cache()


def evaluate(root, arms):
    visuals = root / "visual"
    if not (visuals / "inputs.json").exists():
        prepare(visuals, [root], memory_arms=arms)
    for metric in MODELS:
        if not (visuals / (metric + ".json")).exists():
            score(visuals, metric)
            gc.collect()
            torch.cuda.empty_cache()
    inputs = read(visuals / "inputs.json")
    tables = {m: read(visuals / (m + ".json"))["scores"] for m in MODELS}
    expected = {r["family"] + "/" + r["image"] for r in inputs["rows"] if r["image"]}
    for metric, scores in tables.items():
        assert set(scores) == expected, f"Incomplete {metric} evaluation"
    for row in inputs["rows"]:
        for metric, scores in tables.items():
            key = row["family"] + "/" + row["image"] if row["image"] else None
            values = scores[key] if key else None
            missing_reference = metric == "dino" and inputs["references"][row["family"]]["image"] is None
            assert (values is None) == (key is None or missing_reference)
            if values is not None:
                assert len(values) == 2 and np.isfinite(values).all()
            row[metric] = float(np.mean(values)) if values is not None else None
        row["checked_vqa"] = row["vqa"] if row["nominal"] else 0.
    save(visuals / "endpoints.json", inputs["rows"])


def endpoint_metrics(root):
    visuals = read(root / "visual/endpoints.json")
    groups = defaultdict(dict)
    for item in visuals:
        record = read(Path(item["endpoint"]))
        recount(record)
        assert item["nominal"] == (record["offline_audit"]["status"] == "PASS")
        checked_depth = sum(r.get("load", {}).get("status") == "PASS" for r in record["replay"])
        row = dict(second_piece=float(checked_depth >= 2), checked_parts=checked_depth,
                   all_prefix_pass=float(item["nominal"]), checked_vqa=item["checked_vqa"],
                   **{k: item[k] if item[k] is not None else 0. for k in MODELS},
                   **{k + "_available": item[k] for k in MODELS},
                   **{k: record[k] for k in ("placements", "checks", "draws", "geometry_calls", "seconds")})
        groups[item["arm"]][item["family"], item["seed"]] = row
    return groups


def comparison(left, right):
    assert left.keys() == right.keys()
    intervals = {}
    for metric in METRICS:
        deltas = defaultdict(list)
        for key in sorted(left):
            a, b = left[key][metric], right[key][metric]
            if a is not None and b is not None:
                deltas[key[0]].append(a - b)
        family = np.array([np.mean(x) for x in deltas.values()])
        if family.size:
            boot = np.random.default_rng(1208).choice(family, size=(10000, len(family)), replace=True).mean(1)
            intervals[metric] = dict(delta=float(family.mean()), interval=np.quantile(boot, [.025, .975]).tolist(),
                                     families=len(family), runs=sum(map(len, deltas.values())))
    return intervals


def means(groups):
    return {arm: {key: dict(mean=float(np.mean(vals)) if vals else None, n=len(vals), scheduled=len(rows))
                  for key in METRICS if (vals := [r[key] for r in rows.values() if r[key] is not None]) or rows}
            for arm, rows in groups.items()}


def formatted_means(summary):
    rows = ["| Arm | Second piece | Checked depth | All-prefix PASS | Qualified VQA | Raw VQA | SigLIP2 | DINOv2 | "
            "Placements | Checks | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    metrics = ("second_piece", "checked_parts", "all_prefix_pass", "checked_vqa", "vqa", "siglip",
               "dino", "placements", "checks", "seconds")
    for arm, values in summary.items():
        cells = [arm]
        for metric in metrics:
            item = values[metric]
            value = f"{item['mean']:.4f}" if item["mean"] is not None else "Unavailable"
            if item["n"] != item["scheduled"]:
                value += f" ({item['n']}/{item['scheduled']})"
            cells.append(value)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def formatted_intervals(comparisons):
    rows = ["| Comparison | Metric | Mean difference | 95% interval | Paired runs |",
            "|---|---|---:|---:|---:|"]
    for arm, metrics in comparisons.items():
        for key, value in metrics.items():
            low, high = value["interval"]
            rows.append(f"| {arm} | {key} | {value['delta']:.4f} | [{low:.4f}, {high:.4f}] | {value['runs']} |")
    return "\n".join(rows)


def report(root):
    groups = endpoint_metrics(root)
    assert all(len(rows) == 100 for rows in groups.values()) and set(groups) == set(ARMS)
    pairs = {f"{a} minus {b}": comparison(groups[a], groups[b]) for a, b in
             (("catalogue_root", "catalogue_fixed"), ("catalogue_fixed", "native"), ("catalogue_root", "native"))}
    effect = pairs["catalogue_root minus catalogue_fixed"]
    keep = effect["checked_vqa"]["delta"] > 0 and effect["checked_parts"]["delta"] >= 0
    summary = means(groups)
    rotated = Counter()
    timing = {arm: max(row["seconds"] for row in group.values()) for arm, group in groups.items()}
    for path in (root / "memory_pilot/catalogue_root").glob("*/*.json"):
        result = read(path)
        rotated["triggered"] += any(m["mode"] == "root_frame" for m in result["menus"])
        rotated["committed"] += any(r["source"] == "rotated_start" and r["committed"] for r in result["trace"])
    save(root / "results.json", dict(arms=summary, paired=pairs, carry_root_select=keep, rotation=rotated,
                                     maximum_online_seconds=timing))
    report = [
        "# Stage 1.2 · Root-frame selection",
        "All 300 scheduled runs entered the comparison. Every nonempty output independently passed all prefix checks. "
        "Empty or replay-rejected outputs contribute zero qualified VQA. Missing renders or references contribute "
        "zero to the all-scheduled visual means. The results file also includes conditional visual metrics and their "
        "coverage. Each bootstrap resamples families and retains the paired seeds.",
        f"Alternative frames were tested in {rotated['triggered']}/100 root-selection runs and committed in "
        f"{rotated['committed']}/100. Stage 1.3 uses {'root selection' if keep else 'fixed identity'}.",
        formatted_means(summary),
        formatted_intervals(pairs),
    ]
    (root / "REPORT.md").write_text("\n\n".join(report) + "\n")
    print(report[2], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (STAGE / "REPORT.md").exists():
        raise FileExistsError(STAGE / "REPORT.md")
    table = ORIGINAL / "attachment_table.json"
    profiles = FOLLOWUP / "joint_profiles.json"
    setup(STAGE, DEV, table, profiles, ARMS, resume=args.resume)
    generate_all(STAGE, table, profiles, ARMS)
    evaluate(STAGE, ARMS)
    report(STAGE)


if __name__ == "__main__":
    main()

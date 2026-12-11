"""Audit A0: Validate Fits (SAT) and Stands (BrickBench PyBullet) against OPSD checker on 500 moves."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bricknet

from e2brick_plus.backend import check_collision, realize_graph
from e2brick_plus.opsd.geometry import AssemblyState, DEFAULT_RESOURCES, realize_reseated, reseat_transforms
from e2brick_plus.opsd.judges import pybullet_stability_judge, sat_collision_judge
from e2brick_plus.opsd.physics import load_opsd_profile, opsd_check

W2_GEN = Path("outputs/thesis_physics/physbrick_week2_run_20261208/stage21_harvest/generation/memory_pilot/physbrick_expanded")
OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a0")


def _extract_candidate_moves(max_files: int = 800, seed: int = 20261209) -> list[dict]:
    rng = random.Random(seed)
    files = sorted(W2_GEN.glob("*/*.json"))
    rng.shuffle(files)

    buckets: dict[str, list[dict]] = {"pass": [], "coll": [], "eq_fail": [], "freed": []}
    seen_prog = set()

    def add_candidate(prog: str, fam: str, geom: str, ld: dict, rot: list | None) -> None:
        if prog in seen_prog:
            return
        seen_prog.add(prog)
        status = ld.get("status")
        entry = {"program": prog, "family": fam, "source_geom": geom, "source_load": status, "rotation": rot}
        if geom == "colliding_placements" and len(buckets["coll"]) < 150:
            buckets["coll"].append(entry)
        elif geom == "PASS" and status == "FAIL":
            if any(w in prog.lower() for w in ("hinge", "axle", "pin", "clip", "ball")) and len(buckets["freed"]) < 100:
                buckets["freed"].append(entry)
            elif len(buckets["eq_fail"]) < 150:
                buckets["eq_fail"].append(entry)
        elif geom == "PASS" and status == "PASS" and len(buckets["pass"]) < 175:
            buckets["pass"].append(entry)

    for path in files[:max_files]:
        rec = json.loads(path.read_text())
        rot = rec.get("rotation")
        # Extract rejected/checked moves from menus (native_first attempts)
        for m in rec.get("menus", []):
            if m.get("mode") != "native_first":
                continue
            prefix = m.get("prefix", "")
            for att in m.get("attempts", []):
                act = att.get("action", "")
                if act:
                    add_candidate(prefix + act, rec["family"], att.get("geometry", ""), att.get("load", {}), rot)
        # Also extract committed steps from trace
        prefix = ""
        for ev in rec.get("trace", []):
            for st in ev.get("steps", []):
                act = st.get("action", "")
                if act:
                    add_candidate(prefix + act, rec["family"], st.get("geometry", ""), st.get("load", {}), rot)
                    if st.get("accepted"):
                        prefix += act
        if len(buckets["pass"]) >= 175 and len(buckets["coll"]) >= 150 and len(buckets["eq_fail"]) >= 125 and len(buckets["freed"]) >= 50:
            break

    selected = []
    for key, cap in (("pass", 175), ("coll", 150), ("eq_fail", 125), ("freed", 50)):
        selected.extend(buckets[key][:cap])
    # Top up to 500 if any bucket was short
    for key in ("eq_fail", "pass", "coll", "freed"):
        if len(selected) >= 500:
            break
        used = {x["program"] for x in selected}
        for item in buckets[key]:
            if item["program"] not in used:
                selected.append(item)
                used.add(item["program"])
                if len(selected) >= 500:
                    break
    return selected[:500]


def _eval_one(item: dict) -> dict:
    import numpy as np
    profile = load_opsd_profile()
    tree = bricknet.parse_sample(item["program"])
    if tree.error:
        return {**item, "parse_error": True}
    graph = bricknet.tree_to_graph(tree.tree)
    pose, mats = realize_graph(graph)
    if mats is None:
        return {**item, "realize_error": pose.reason}
    if item.get("rotation") is not None:
        rot = np.asarray(item["rotation"], dtype=float)
        mats = mats.copy()
        mats[:, :3, :] = rot @ mats[:, :3, :]
    try:
        mats, _ = reseat_transforms(graph.part_ids, mats, DEFAULT_RESOURCES)
    except (OSError, ValueError):
        return {**item, "missing_geom": True}

    from dataclasses import replace

    posed = replace(graph, transforms=mats)
    bn_col = check_collision(posed.part_ids, mats, DEFAULT_RESOURCES)
    sat_col = sat_collision_judge(posed, DEFAULT_RESOURCES)

    out = {
        **item,
        "depth": len(posed.part_ids),
        "bn_collision": bn_col.status,
        "sat_collision": sat_col["status"],
        "sat_pen_ldu": sat_col.get("max_penetration_ldu"),
    }
    if bn_col.status == "PASS":
        lp = opsd_check(posed, profile=profile, resources=DEFAULT_RESOURCES)
        pb = pybullet_stability_judge(posed, profile=profile, resources=DEFAULT_RESOURCES, sim_seconds=1.5)
        out.update({
            "opsd_status": lp["status"],
            "opsd_category": lp["opsd_category"],
            "opsd_reason": lp.get("opsd_reason"),
            "pb_status": pb["status"],
            "pb_disp_ldu": pb.get("max_disp_ldu"),
            "pb_tilt_deg": pb.get("max_tilt_deg"),
        })
    return out


def _export_physical_packet(rows: list[dict], out_dir: Path) -> None:
    from experiments.connection_transfer.depth_preview import render_view, triangles

    packet_dir = out_dir / "physical_30_packet"
    packet_dir.mkdir(parents=True, exist_ok=True)
    passing = [r for r in rows if r.get("opsd_category") == "pass" and r.get("pb_status") == "PASS" and r.get("depth", 0) >= 3][:15]
    failing = [r for r in rows if r.get("opsd_category") == "fail" and r.get("pb_status") == "FAIL" and r.get("depth", 0) >= 3][:15]
    chosen = [("PASS", r) for r in passing] + [("FAIL", r) for r in failing]

    sheet_path = packet_dir / "physical_validation_sheet.csv"
    with sheet_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "opsd_label", "pb_status", "depth", "ldr_file", "front_png", "observed_real_outcome", "notes"])
        for idx, (lbl, r) in enumerate(chosen, 1):
            cid = f"P{idx:02d}"
            g = bricknet.tree_to_graph(bricknet.parse_sample(r["program"]).tree)
            _, mats = realize_graph(g)
            mats, _ = reseat_transforms(g.part_ids, mats, DEFAULT_RESOURCES)
            from dataclasses import replace
            posed = replace(g, transforms=mats)
            ldr = bricknet.graph_to_ldr(posed)
            ldr_file = packet_dir / f"{cid}.ldr"
            ldr_file.write_text(ldr)
            data = triangles(posed)
            render_view(data, -0.4, 384).save(packet_dir / f"{cid}_front.png")
            writer.writerow([cid, lbl, r["pb_status"], r["depth"], ldr_file.name, f"{cid}_front.png", "PENDING_PHYSICAL_TEST", ""])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    items = _extract_candidate_moves()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_eval_one, items, chunksize=8))

    fits_eval = [r for r in rows if r.get("bn_collision") in {"PASS", "FAIL"} and r.get("sat_collision") in {"PASS", "FAIL"}]
    fits_agree = sum(r["bn_collision"] == r["sat_collision"] for r in fits_eval)
    fits_rate = fits_agree / max(1, len(fits_eval))
    fits_cm = Counter((r["bn_collision"], r["sat_collision"]) for r in fits_eval)

    # Stands: exclude unverifiable/uncertain from determinate comparison, and also report overall
    stands_det = [
        r for r in rows
        if r.get("opsd_category") in {"pass", "fail"} and r.get("pb_status") in {"PASS", "FAIL"}
    ]
    stands_agree = sum(
        (r["opsd_category"] == "pass") == (r["pb_status"] == "PASS") for r in stands_det
    )
    stands_rate = stands_agree / max(1, len(stands_det))
    stands_cm = Counter((r["opsd_category"], r["pb_status"]) for r in stands_det)

    # Compare vs old un-fixed rigid-vs-pybullet (where uncertain was treated as FAIL)
    stands_all_fail = [
        r for r in rows
        if r.get("opsd_status") in {"PASS", "FAIL"} and r.get("pb_status") in {"PASS", "FAIL"}
    ]
    stands_raw_agree = sum((r["opsd_status"] == "PASS") == (r["pb_status"] == "PASS") for r in stands_all_fail)
    stands_raw_rate = stands_raw_agree / max(1, len(stands_all_fail))

    cat_counts = Counter(r.get("opsd_category", "geom_fail") for r in rows)
    _export_physical_packet(rows, args.out)

    results = {
        "total_sampled": len(rows),
        "fits": {
            "evaluated": len(fits_eval),
            "agree": fits_agree,
            "agreement_rate": fits_rate,
            "confusion": {f"{k[0]}_vs_{k[1]}": v for k, v in fits_cm.items()},
            "go_threshold": 0.90,
            "pass": fits_rate >= 0.90,
        },
        "stands": {
            "determinate_evaluated": len(stands_det),
            "determinate_agree": stands_agree,
            "determinate_agreement_rate": stands_rate,
            "confusion": {f"{k[0]}_vs_{k[1]}": v for k, v in stands_cm.items()},
            "raw_including_freed_uncertain_evaluated": len(stands_all_fail),
            "raw_agreement_rate": stands_raw_rate,
            "go_threshold": 0.90,
            "pass": stands_rate >= 0.90,
        },
        "opsd_categories": dict(cat_counts),
        "go": (fits_rate >= 0.90) and (stands_rate >= 0.90),
    }
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    report = [
        "# Audit A0 · Label Validation vs Independent Judges",
        f"Evaluated **{len(rows)}** sampled moves from Week 2 harvest traces.",
        f"- **Fits (BrickNet collision vs independent Convex-Subhull SAT):** {fits_agree}/{len(fits_eval)} = **{fits_rate:.1%}** (gate >= 90%: {'PASS' if results['fits']['pass'] else 'FAIL'})",
        f"- **Stands (OPSD Support LP determinate pass/fail vs independent BrickBench PyBullet):** {stands_agree}/{len(stands_det)} = **{stands_rate:.1%}** (gate >= 90%: {'PASS' if results['stands']['pass'] else 'FAIL'})",
        f"- **Stands including freed-axis `uncertain` rows treated as raw FAIL:** {stands_raw_agree}/{len(stands_all_fail)} = {stands_raw_rate:.1%}",
        f"- **OPSD label breakdown:** {dict(cat_counts)}",
        "- **30-build physical validation packet:** exported to `physical_30_packet/` (`PENDING_PHYSICAL_TEST`).",
        f"- **Overall A0 Verdict:** **{'GO' if results['go'] else 'NO-GO'}**",
    ]
    (args.out / "REPORT.md").write_text("\n\n".join(report) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

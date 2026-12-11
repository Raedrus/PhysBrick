"""Multi-arm evaluation suite (8-view + 2-view VQA/SigLIP2/DINOv2, PyBullet + SAT, 3-way contrasts)."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import bricknet
import numpy as np
import torch

from attachments import FAMILY_FILE, REG, graphs
from e2brick_plus.backend import realize_graph
from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.config import InferenceConfig, RewardConfig
from e2brick_plus.opsd.controller import generate_opsd, make_model_proposer
from e2brick_plus.opsd.evaluation import (
    evaluate_independent_judges,
    paired_bootstrap_contrast,
    render_cohort_views,
    score_visual_metrics,
)
from e2brick_plus.opsd.geometry import DEFAULT_RESOURCES, reseat_transforms
from e2brick_plus.opsd.models import load_base_model
from e2brick_plus.opsd.physics import load_opsd_profile, replay_opsd

DEV_COHORT_DEFAULT = Path("outputs/thesis_physics/physbrick_week1_20261208/cohort/dev_cohort.json")
SEALED_COHORT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/cohorts/test_cohort_SEALED.json")
DPOP_ADAPTER_DEFAULT = Path("outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter")


def _parse_arm_spec(spec: str) -> dict:
    """Parse `<arm_name>:<kind>:<path_or_none>` or named preset."""
    parts = spec.split(":", 2)
    name = parts[0]
    kind = parts[1] if len(parts) > 1 else name
    ckpt = parts[2] if len(parts) > 2 and parts[2] not in ("", "none", "None") else None
    return {"name": name, "kind": kind, "checkpoint": ckpt}


def _build_reference_renders(cases: list[dict], views_dir: Path) -> dict[str, str | None]:
    known = {r["group_id"]: r for r in map(json.loads, FAMILY_FILE.open())}
    with np.load(REG / "derived_graphs.npz") as d:
        arrays = {k: d[k] for k in d.files}

    refs: dict[str, str | None] = {}
    dummy_records = []
    tmp_dir = views_dir / "_ref_ldrs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        fam = c["family"]
        if fam in refs or fam not in known:
            refs.setdefault(fam, None)
            continue
        _, graph = next(graphs([known[fam]], arrays))
        _, mats = realize_graph(graph)
        if mats is None:
            refs[fam] = None
            continue
        mats, _ = reseat_transforms(graph.part_ids, mats, DEFAULT_RESOURCES)
        cad = bricknet.graph_to_ldr(replace(graph, transforms=mats))
        key = "ref_" + hashlib.sha256(cad.encode()).hexdigest()[:16]
        ldr = tmp_dir / f"{key}.ldr"
        if not ldr.is_file():
            ldr.write_text(cad)
        refs[fam] = key
        dummy_records.append({"image_key": key, "ldr_path": str(ldr)})
    if dummy_records:
        render_cohort_views(dummy_records, views_dir)
    return refs


def _export_blind_packet(cases: list[dict], run_rows: list[dict], out_dir: Path, n_families: int = 20, seed: int = 20261209) -> None:
    packet = out_dir / "blind_audit"
    if (packet / "grading_sheet.csv").is_file():
        return
    packet.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    arms = sorted({r["arm"] for r in run_rows})
    chosen_fams = sorted({c["family"] for c in cases})[:n_families]
    by_fam_arm = {(r["family"], r["arm"]): r for r in run_rows if r["seed"] == 0}

    key_map = {}
    sheet_rows = []
    codes = [chr(ord("A") + i) for i in range(len(arms))]
    for idx, fam in enumerate(chosen_fams, 1):
        cid = f"case_{idx:02d}"
        shuffled = list(arms)
        rng.shuffle(shuffled)
        key_map[cid] = dict(zip(codes, shuffled))
        for code, arm in zip(codes, shuffled):
            r = by_fam_arm[(fam, arm)]
            front = f"views/{r['image_key']}/front.png" if r.get("image_key") else ""
            back = f"views/{r['image_key']}/back.png" if r.get("image_key") else ""
            sheet_rows.append([cid, code, r["caption"], front, back, "", "", ""])

    (packet / "arm_key_SEALED.json").write_text(json.dumps(key_map, indent=2) + "\n")
    with (packet / "grading_sheet.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "code", "caption", "front", "back", "features_present", "features_missing_or_indeterminate", "notes"])
        w.writerows(sheet_rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cohort", type=Path, default=DEV_COHORT_DEFAULT)
    p.add_argument("--authorize-unseal", action="store_true")
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--float32", action="store_true", help="Run the decoder in FP32 for every arm")
    p.add_argument("--arms", nargs="+", required=True, help="Arm specs: name:kind:checkpoint_or_none")
    p.add_argument("--contrast-anchors", nargs="+", default=["winner_sft", "base"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--step-width", type=int, default=2)
    p.add_argument("--skip-visuals", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if "SEALED" in args.cohort.name and not args.authorize_unseal:
        raise PermissionError("Refusing to evaluate sealed test cohort without --authorize-unseal")

    if args.out.exists() and not args.resume:
        raise FileExistsError(f"Use --resume for {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    cases = json.loads(args.cohort.read_text())["cases"]
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    arm_specs = [_parse_arm_spec(s) for s in args.arms]
    profile = load_opsd_profile()
    rescue = CatalogueRescue(resources=DEFAULT_RESOURCES)
    reward_cfg = RewardConfig()

    runs_root = args.out / "runs"
    for spec in arm_specs:
        arm_name = spec["name"]
        kind = spec["kind"]
        ckpt = spec["checkpoint"]
        mechanics = kind != "geom_only_base"
        cfg = InferenceConfig(
            root_width=4,
            step_width=args.step_width,
            lookahead_drafts=2,
            use_dead_end_veto=True,
            use_catalogue_rescue=True,
            max_backtracks=2,
            mechanics=mechanics,
            collect_data=False,
        )

        # Determine pending runs before loading model
        pending = []
        for case in cases:
            for seed in args.seeds:
                out_json = runs_root / arm_name / str(seed) / f"{case['id']}.json"
                if not out_json.is_file():
                    pending.append((case, seed, out_json))

        if pending:
            model_kwargs = {"as_float32": args.float32}
            if kind == "dpop_mixed_mid":
                ad_path = Path(ckpt) if ckpt else DPOP_ADAPTER_DEFAULT
                model, tok = load_base_model(args.model_size, adapter_path=ad_path, merge_adapter=True, **model_kwargs)
            elif ckpt is not None:
                ckpt_p = Path(ckpt)
                if (ckpt_p / "adapter_model.safetensors").is_file():
                    model, tok = load_base_model(args.model_size, adapter_path=ckpt_p, merge_adapter=True, **model_kwargs)
                else:
                    model, tok = load_base_model(args.model_size, merged_checkpoint=ckpt_p, **model_kwargs)
            else:
                model, tok = load_base_model(args.model_size, **model_kwargs)

            proposer = make_model_proposer(model, tok, compute_logps=False)
            for idx, (case, seed, out_json) in enumerate(pending, 1):
                out_json.parent.mkdir(parents=True, exist_ok=True)
                state, rec, _ = generate_opsd(
                    case["caption"],
                    proposer,
                    tokenizer=tok,
                    cfg=cfg,
                    reward_cfg=reward_cfg,
                    profile=profile,
                    resources=DEFAULT_RESOURCES,
                    rescue_helper=rescue,
                    seed=seed,
                    family=case["family"],
                    stratum=case.get("stratum", ""),
                    model_name=arm_name,
                )
                # Independent replay certification under OPSD mechanics
                if state.depth > 0:
                    ldr_text = bricknet.graph_to_ldr(state.graph)
                    out_json.with_suffix(".ldr").write_text(ldr_text)
                    ver_state, receipts = replay_opsd(rec["program"], rec["frame"], profile=profile, mechanics=True)
                    rec["offline_all_prefix_pass"] = ver_state is not None and ver_state.depth == rec["depth"]
                    rec["offline_replay_checked"] = len(receipts)
                else:
                    rec["offline_all_prefix_pass"] = False
                    rec["offline_replay_checked"] = 0
                out_json.write_text(json.dumps(rec, indent=2) + "\n")
                if idx % 20 == 0 or idx == len(pending):
                    print(f"[eval {arm_name}] {idx}/{len(pending)} ({case['id']} s={seed} depth={rec['depth']} stop={rec['stop']})", flush=True)
            del proposer, model
            gc.collect()
            torch.cuda.empty_cache()

    # Collect all run records
    all_rows = []
    for spec in arm_specs:
        arm_name = spec["name"]
        for case in cases:
            for seed in args.seeds:
                p_json = runs_root / arm_name / str(seed) / f"{case['id']}.json"
                rec = json.loads(p_json.read_text())
                ldr = p_json.with_suffix(".ldr")
                img_key = hashlib.sha256(ldr.read_text().encode()).hexdigest()[:20] if (rec["depth"] > 0 and ldr.is_file()) else None
                all_rows.append({
                    **rec,
                    "arm": arm_name,
                    "case_id": case["id"],
                    "ldr_path": str(ldr) if ldr.is_file() else None,
                    "image_key": img_key,
                })

    # Independent judges (PyBullet & SAT)
    all_rows = evaluate_independent_judges(all_rows, profile=profile, resources=DEFAULT_RESOURCES)

    # Render + Visual scores (8-view + 2-view)
    views_dir = args.out / "views"
    visual_dir = args.out / "visual"
    if not args.skip_visuals:
        render_cohort_views(all_rows, views_dir)
        refs = _build_reference_renders(cases, views_dir)
        vis = score_visual_metrics(all_rows, views_dir, refs, visual_dir)
        for row in all_rows:
            k = f"{row['family']}/{row['image_key']}" if row.get("image_key") else None
            nominal = bool(row.get("offline_all_prefix_pass"))
            for metric in ("vqa", "siglip", "dino"):
                entry = vis[metric].get(k) if k else None
                v8 = entry["v8_max"] if entry is not None else 0.0
                v2 = entry["v2_mean"] if entry is not None else 0.0
                if metric == "dino" and entry is None and k is not None:
                    row[f"raw_{metric}_8v"] = None
                    row[f"raw_{metric}_2v"] = None
                    row[f"checked_{metric}_8v"] = None
                else:
                    row[f"raw_{metric}_8v"] = v8
                    row[f"raw_{metric}_2v"] = v2
                    row[f"checked_{metric}_8v"] = v8 if nominal else 0.0
                    row[f"checked_{metric}_2v"] = v2 if nominal else 0.0
    else:
        for row in all_rows:
            for metric in ("vqa", "siglip", "dino"):
                row[f"raw_{metric}_8v"] = 0.0
                row[f"raw_{metric}_2v"] = 0.0
                row[f"checked_{metric}_8v"] = 0.0

    # Compute binary/scalar summary fields per run
    for row in all_rows:
        row["stall"] = float(row["stop"] == "candidate_pool_exhausted")
        row["empty"] = float(row["depth"] == 0)
        row["early_eos"] = float(row["stop"] == "eos" and row["depth"] <= 4)
        row["pass_rate"] = float(bool(row["offline_all_prefix_pass"]))
        row["pybullet_pass"] = float(row["pybullet_status"] == "PASS")
        row["sat_pass"] = float(row["sat_status"] == "PASS")

    # Summarize per arm
    metrics_list = (
        "raw_vqa_8v",
        "raw_vqa_2v",
        "checked_vqa_8v",
        "raw_siglip_8v",
        "raw_dino_8v",
        "pass_rate",
        "pybullet_pass",
        "sat_pass",
        "stall",
        "depth",
        "empty",
        "early_eos",
        "draws",
        "checks",
        "vetoes",
        "backtracks",
        "seconds",
    )
    by_arm = {spec["name"]: {} for spec in arm_specs}
    for row in all_rows:
        by_arm[row["arm"]][(row["family"], row["seed"])] = row

    arm_summaries = {}
    for arm, group in by_arm.items():
        s = {}
        for m in metrics_list:
            vals = [r[m] for r in group.values() if r.get(m) is not None]
            s[m] = float(np.mean(vals)) if vals else None
        s["n_runs"] = len(group)
        s["stops"] = dict(Counter(r["stop"] for r in group.values()))
        arm_summaries[arm] = s

    # Compare against each requested anchor present in this panel.
    contrasts = {}
    arm_names = [s["name"] for s in arm_specs]
    anchors = [a for a in args.contrast_anchors if a in by_arm]
    for ref_arm in anchors:
        for cand_arm in arm_names:
            if cand_arm == ref_arm:
                continue
            cname = f"{cand_arm} minus {ref_arm}"
            contrasts[cname] = {}
            for mode in ("all_runs", "both_non_empty", "equal_part_count"):
                contrasts[cname][mode] = {
                    m: paired_bootstrap_contrast(by_arm[cand_arm], by_arm[ref_arm], m, mode=mode)
                    for m in ("raw_vqa_8v", "raw_vqa_2v", "checked_vqa_8v", "pass_rate", "stall", "depth")
                }

    _export_blind_packet(cases, all_rows, args.out)
    payload = {
        "cohort": str(args.cohort),
        "cases": len(cases),
        "seeds": args.seeds,
        "float32_decoder": args.float32,
        "arms": arm_summaries,
        "contrasts": contrasts,
    }
    (args.out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows))

    # Markdown report
    hdr = "| Arm | Raw VQA (8v) | Raw VQA (2v) | Checked VQA | SigLIP2 | DINOv2 | Pass | PyBullet | SAT | Stall | Parts | Empty | Draws | Checks | Sec |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    md_rows = [hdr, sep]
    for arm, s in arm_summaries.items():
        fmt = lambda x: f"{x:.4f}" if x is not None else "N/A"
        md_rows.append(
            f"| {arm} | {fmt(s['raw_vqa_8v'])} | {fmt(s['raw_vqa_2v'])} | {fmt(s['checked_vqa_8v'])} | "
            f"{fmt(s['raw_siglip_8v'])} | {fmt(s['raw_dino_8v'])} | {fmt(s['pass_rate'])} | {fmt(s['pybullet_pass'])} | "
            f"{fmt(s['sat_pass'])} | {fmt(s['stall'])} | {s['depth']:.2f} | {fmt(s['empty'])} | "
            f"{s['draws']:.1f} | {s['checks']:.1f} | {s['seconds']:.2f} |"
        )
    report_lines = [f"# Evaluation Suite ({len(cases)} families x {len(args.seeds)} seeds)", "\n".join(md_rows)]
    for cname, modes in contrasts.items():
        report_lines.append(f"## {cname}")
        for mode, m_map in modes.items():
            v = m_map.get("raw_vqa_8v")
            if v:
                report_lines.append(
                    f"- **{mode}** (`n={v['runs']}` runs, `{v['families']}` families): "
                    f"raw_vqa_8v `{v['delta']:+.4f}` [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
                )
    (args.out / "REPORT.md").write_text("\n\n".join(report_lines) + "\n")
    print(json.dumps(arm_summaries, indent=2))


if __name__ == "__main__":
    main()

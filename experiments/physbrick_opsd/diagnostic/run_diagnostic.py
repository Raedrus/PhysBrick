"""Paired caption-generation diagnostic. All reference data is held outside decoding."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic

import bricknet
import torch
from transformers import AutoModel, AutoProcessor

from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.config import InferenceConfig
from e2brick_plus.opsd.controller import OPSDLedger, generate_opsd, make_model_proposer, seed_for
from e2brick_plus.opsd.evaluation import TWO_VIEW_ANGLES
from e2brick_plus.opsd.judges import pybullet_stability_judge, sat_collision_judge
from e2brick_plus.opsd.models import MODEL_PRESETS, _resolve_repo_path, load_base_model
from e2brick_plus.opsd.physics import load_opsd_profile, replay_opsd
from experiments.connection_transfer.depth_preview import render_view, triangles

from search import costs, design_order, fixed_search
from support_release import certify_table_plan

ROOT = Path("outputs/thesis_physics/physbrick_opsd_20261209")
OUT = ROOT / "controller_diagnostic_20261210"
DEV = Path("outputs/thesis_physics/physbrick_week1_20261208/cohort/dev_cohort.json")
ARMS = ("baseline", "controller_fixes", "design_first")
SLOTS = 4
LIMIT = 160
SECONDS = 180
RANKER = "google/siglip2-base-patch16-224"
BASE_CONFIG = InferenceConfig(root_width=4, step_width=4, lookahead_drafts=4)
COSTS = ("draws", "placements", "checks", "geometry_calls", "model_calls")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def panel():
    gallery = json.loads((ROOT / "rollout_quality_20261210/audit.json").read_text())["gallery"]
    cases = []
    for row in gallery:
        cid = row["id"]
        rec = json.loads((ROOT / f"pipeline/round_{cid[1]}/collect/runs/{cid}.json").read_text())
        assert rec["caption"] == row["caption"]
        cases.append({"id": cid, "panel": "gallery", "caption": row["caption"],
                      "family": rec["family"], "seeds": [rec["seed"]]})
    for row in json.loads(DEV.read_text())["cases"][:10]:
        cases.append({"id": row["id"], "panel": "dev", "caption": row["caption"],
                      "family": row["family"], "seeds": [0, 1]})
    assert len({row["family"] for row in cases}) == len(cases) == 18
    return cases


class VisualRanker:
    def __init__(self):
        self.path = _resolve_repo_path(RANKER)
        self.processor = AutoProcessor.from_pretrained(self.path, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True,
                                              dtype=torch.bfloat16).cuda().eval()
        self.cache = {}

    @torch.inference_mode()
    def score(self, caption, cad):
        key = (caption, hashlib.sha256(cad.encode()).hexdigest())
        if key not in self.cache:
            mesh = triangles(bricknet.parse_ldr(cad))
            images = [render_view(mesh, angle, 224) for angle in TWO_VIEW_ANGLES]
            inputs = self.processor(images=images, text=[caption], padding="max_length",
                                    truncation=True, max_length=64, return_tensors="pt").to("cuda")
            result = self.model(input_ids=inputs.input_ids, pixel_values=inputs.pixel_values.to(torch.bfloat16))
            self.cache[key] = result.logits_per_image.float().sigmoid().mean().item()
        return self.cache[key]


def certify(state, profile, *, plan=None, design=None, **verification_options):
    if plan is not None:
        return certify_table_plan(plan, state.graph if design is None else design, profile, **verification_options)
    rebuilt, receipts = replay_opsd(state.text, state.frame, profile=profile, mechanics=True)
    verdict = {"prefixes": len(receipts), "strict_pass": rebuilt is not None and rebuilt.depth == state.depth}
    if verdict["strict_pass"]:
        verdict.update(sat=sat_collision_judge(rebuilt.graph)["status"],
                       pybullet=pybullet_stability_judge(rebuilt.graph, profile)["status"])
    return verdict


def rollout(case, seed, arm, proposer, ranker, profile, rescue, config, budget, slots, seconds, target_parts):
    caption = case["caption"]
    exact_parts = case.get("native_target_parts")
    if exact_parts is not None:
        config = replace(config, depth_limit=exact_parts, min_eos_parts=exact_parts)
    started = monotonic()
    limit = started + seconds
    counters = Counter()
    candidates = []
    for slot in range(slots):
        branch_seed = seed if not slot else seed_for(f"{seed}/restart/{slot}", caption)
        remaining = limit - monotonic()
        if remaining <= 0:
            break
        design = arm == "design_first"
        branch_budget = budget // slots
        cap = 3 * branch_budget // 5 if design else branch_budget
        cfg = replace(config, draw_limit=4 * branch_budget // 5 if design else cap, placement_limit=cap,
                      check_limit=cap, geometry_limit=cap, seconds=remaining,
                      mechanics=not design, use_dead_end_veto=not design)
        if arm == "controller_fixes":
            state, record = fixed_search(caption, proposer, cfg, branch_seed, profile, rescue)
        else:
            state, record, _ = generate_opsd(caption, proposer, cfg=cfg, profile=profile,
                                            rescue_helper=rescue, seed=branch_seed)
        counters.update({key: record[key] for key in COSTS})
        score = None
        if state.depth and (exact_parts is None or state.depth == exact_parts) and monotonic() < limit:
            score = ranker.score(caption, bricknet.graph_to_ldr(state.graph))
        candidates.append((state, {
            "slot": slot, "seed": branch_seed, "score": score, "parts": state.depth,
            "stop": record["stop"], "frame": state.frame, "program": state.text,
            "cost": {key: record[key] for key in COSTS}, "trace": record["trace"],
        }))

    ranked = sorted(((s, r) for s, r in candidates if r["score"] is not None),
                    key=lambda item: (item[0].depth < target_parts, -item[1]["score"]))
    final = chosen = None
    for index, (state, candidate) in enumerate(ranked):
        if monotonic() >= limit:
            break
        if arm == "design_first":
            remaining = budget - counters["placements"]
            allowance = remaining // (len(ranked) - index)
            if allowance < state.depth:
                candidate["order_status"] = "budget"
                continue
            cfg = replace(config, placement_limit=allowance, check_limit=allowance,
                          geometry_limit=allowance)
            ledger = OPSDLedger(limit, cfg)
            attempts = []
            state = design_order(state, ledger, profile, attempts)
            counters.update({key: value for key, value in costs(ledger).items() if key in COSTS})
            candidate["order_attempts"] = attempts
            candidate["order_cost"] = {key: value for key, value in costs(ledger).items() if key in COSTS}
            candidate["order_status"] = "pass" if state is not None else "no_order_in_budget"
            if state is None:
                continue
        verdict = certify(state, profile)
        candidate["verification"] = verdict
        if verdict["strict_pass"] and verdict.get("sat") == "PASS" and verdict.get("pybullet") == "PASS":
            final, chosen = state, candidate["slot"]
            break

    assert all(counters[key] <= budget for key in ("draws", "placements", "checks", "geometry_calls"))
    stamp = "delivered" if final is not None else "no_certified_endpoint"
    if exact_parts is not None and all(candidate["parts"] != exact_parts for _, candidate in candidates):
        stamp = "target_size_unreached"
    return final, {
        "arm": arm, "case_id": case["id"], "family": case["family"], "caption": caption,
        "panel": case["panel"], "title": case.get("title"), "seed": seed,
        "delivered": final is not None, "status": stamp,
        "depth": final.depth if final is not None else 0, "chosen_slot": chosen,
        "program": final.text if final is not None else None, "frame": final.frame if final is not None else None,
        "seconds": monotonic() - started, "cost": dict(counters),
        "candidates": [candidate for _, candidate in candidates],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--panel", type=Path, help="JSON file with a cases list for an additional panel")
    parser.add_argument("--budget", type=int, default=LIMIT)
    parser.add_argument("--slots", type=int, default=SLOTS)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--depth-limit", type=int, default=BASE_CONFIG.depth_limit)
    parser.add_argument("--min-eos-parts", type=int, default=BASE_CONFIG.min_eos_parts)
    parser.add_argument("--target-parts", type=int, default=0)
    parser.add_argument("--model-size", choices=MODEL_PRESETS, default="0.6b")
    parser.add_argument("--bfloat16", action="store_true", help="Keep the decoder in native BrickNet precision")
    parser.add_argument("--case", action="append")
    parser.add_argument("--arm", choices=ARMS, action="append")
    args = parser.parse_args()
    if not (1 <= args.slots <= args.budget and args.seconds > 0 and
            1 <= args.min_eos_parts <= args.depth_limit and 0 <= args.target_parts <= args.depth_limit):
        parser.error("Invalid search budget or part limits")
    config = replace(BASE_CONFIG, depth_limit=args.depth_limit, min_eos_parts=args.min_eos_parts)
    cases = json.loads(args.panel.read_text())["cases"] if args.panel else panel()
    assert len({row["id"] for row in cases}) == len({row["family"] for row in cases}) == len(cases)
    if any("native_target_parts" in case and (
        type(case["native_target_parts"]) is not int or not 1 <= case["native_target_parts"] <= args.depth_limit
    ) for case in cases):
        parser.error("Each native_target_parts value must be a positive integer within --depth-limit")
    preset = MODEL_PRESETS[args.model_size]
    manifest = {
        "cases": cases, "arms": ARMS, "model": preset,
        "checkpoint_paths": [_resolve_repo_path(name).as_posix() for name in
                             [preset["base_repo"], *preset["adapters"]]],
        "decoder_dtype": "bfloat16" if args.bfloat16 else "float32_after_merge",
        "budget_per_arm_case_seed": {"concrete_placements": args.budget, "native_draws": args.budget,
                                     "mechanics_calls": args.budget, "seconds": args.seconds,
                                     "depth": args.depth_limit, "restart_slots": args.slots},
        "selection": RANKER,
        "certification": "strict OPSD all-prefix replay, endpoint SAT and endpoint PyBullet",
    }
    if any("native_target_parts" in case for case in cases):
        manifest["size_policy"] = {"exact_parts_from_case": "native_target_parts"}
    elif args.min_eos_parts != BASE_CONFIG.min_eos_parts or args.target_parts:
        manifest["size_policy"] = {"min_eos_parts": args.min_eos_parts, "target_parts": args.target_parts}
    path = args.out / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(manifest)), "Protocol changed"
    else:
        save(path, manifest)

    pending = []
    for case in cases:
        if args.case and case["id"] not in args.case:
            continue
        for seed in case["seeds"]:
            for arm in args.arm or ARMS:
                result = args.out / "runs" / arm / f"{case['id']}_s{seed}.json"
                if not result.exists():
                    pending.append((case, seed, arm, result))
    if not pending:
        return

    model, tok = load_base_model(args.model_size, as_float32=not args.bfloat16)
    ordinary = make_model_proposer(model, tok, compute_logps=False)
    scored = make_model_proposer(model, tok, compute_logps=True)
    ranker = VisualRanker()
    profile = load_opsd_profile()
    rescue = CatalogueRescue()
    for idx, (case, seed, arm, result) in enumerate(pending, 1):
        proposer = scored if arm == "controller_fixes" else ordinary
        state, row = rollout(case, seed, arm, proposer, ranker, profile, rescue, config,
                             args.budget, args.slots, args.seconds, args.target_parts)
        ldr = result.with_suffix(".ldr")
        ldr.parent.mkdir(parents=True, exist_ok=True)
        if state is not None:
            ldr.write_text(bricknet.graph_to_ldr(state.graph))
            row["ldr_path"] = ldr.as_posix()
            row["image_key"] = hashlib.sha256(ldr.read_bytes()).hexdigest()[:20]
        save(result, row)
        print(f"{idx}/{len(pending)} {case['id']} seed={seed} {arm} "
              f"{row['status']} depth={row['depth']} draws={row['cost']['draws']} "
              f"placements={row['cost']['placements']} sec={row['seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()

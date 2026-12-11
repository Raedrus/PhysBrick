"""Run the 10-category x 20-caption = 200-caption diagnostic pilot (NOT for training)."""
from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import bricknet
import torch

from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.cohorts import build_category_pilot
from e2brick_plus.opsd.config import InferenceConfig, RewardConfig
from e2brick_plus.opsd.controller import generate_opsd, make_model_proposer
from e2brick_plus.opsd.geometry import DEFAULT_RESOURCES
from e2brick_plus.opsd.models import load_base_model
from e2brick_plus.opsd.physics import load_opsd_profile

OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/category_pilot")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--per-category", type=int, default=20)
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--exclude-cohort-json", type=Path, default=None)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cohort_path = args.out / "pilot_cohort.json"
    if cohort_path.is_file() and args.resume:
        cases = json.loads(cohort_path.read_text())["cases"]
    else:
        excl = set()
        if args.exclude_cohort_json and args.exclude_cohort_json.is_file():
            excl = set(json.loads(args.exclude_cohort_json.read_text())["family_ids"])
        cases = build_category_pilot(per_category=args.per_category, exclude_families=excl)
        cohort_path.write_text(json.dumps({"cases": cases}, indent=2) + "\n")

    cfg = InferenceConfig(
        root_width=4,
        step_width=4,
        lookahead_drafts=2,
        use_dead_end_veto=True,
        use_catalogue_rescue=True,
        max_backtracks=2,
        placement_limit=160,
        check_limit=160,
        draw_limit=160,
        collect_data=True,
    )
    reward_cfg = RewardConfig()
    profile = load_opsd_profile()
    rescue = CatalogueRescue(resources=DEFAULT_RESOURCES)

    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    pending = [c for c in cases if not (runs_dir / f"{c['id']}.json").is_file()]
    if pending:
        model, tok = load_base_model(args.model_size)
        proposer = make_model_proposer(model, tok, compute_logps=True)
        for idx, case in enumerate(pending, 1):
            state, rec, step_rows = generate_opsd(
                case["caption"],
                proposer,
                tokenizer=tok,
                cfg=cfg,
                reward_cfg=reward_cfg,
                profile=profile,
                resources=DEFAULT_RESOURCES,
                rescue_helper=rescue,
                seed=0,
                family=case["family"],
                stratum=case["stratum"],
                model_name=f"BrickNet-{args.model_size}-SFT",
                round_idx=0,
            )
            run_path = runs_dir / f"{case['id']}.json"
            steps_path = runs_dir / f"{case['id']}_steps.jsonl"
            run_path.write_text(json.dumps(rec, indent=2) + "\n")
            steps_path.write_text("".join(json.dumps(s) + "\n" for s in step_rows))
            if state.depth > 0:
                (runs_dir / f"{case['id']}.ldr").write_text(bricknet.graph_to_ldr(state.graph))
            if idx % 20 == 0 or idx == len(pending):
                print(f"Category pilot {idx}/{len(pending)} ({case['id']} depth={rec['depth']} stop={rec['stop']} {rec['seconds']:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate pilot_steps.jsonl and summary
    all_runs = [json.loads((runs_dir / f"{c['id']}.json").read_text()) for c in cases]
    steps_out = args.out / "pilot_steps.jsonl"
    with steps_out.open("w") as f:
        for c in cases:
            sp = runs_dir / f"{c['id']}_steps.jsonl"
            if sp.is_file():
                f.write(sp.read_text())

    stops = Counter(r["stop"] for r in all_runs)
    summary = {
        "total_runs": len(all_runs),
        "mean_depth": sum(r["depth"] for r in all_runs) / len(all_runs),
        "non_empty": sum(r["depth"] > 0 for r in all_runs),
        "stops": dict(stops),
        "stall_rate": stops["candidate_pool_exhausted"] / len(all_runs),
        "mean_seconds": sum(r["seconds"] for r in all_runs) / len(all_runs),
        "mean_draws": sum(r["draws"] for r in all_runs) / len(all_runs),
        "mean_checks": sum(r["checks"] for r in all_runs) / len(all_runs),
        "mean_vetoes": sum(r["vetoes"] for r in all_runs) / len(all_runs),
        "mean_backtracks": sum(r["backtracks"] for r in all_runs) / len(all_runs),
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

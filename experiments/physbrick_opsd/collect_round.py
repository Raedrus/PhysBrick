"""Resumable on-policy rollout collector for one OPSD training round (Page 5)."""
from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import torch

from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.config import InferenceConfig, RewardConfig
from e2brick_plus.opsd.controller import generate_opsd, make_model_proposer
from e2brick_plus.opsd.geometry import DEFAULT_RESOURCES
from e2brick_plus.opsd.models import load_base_model
from e2brick_plus.opsd.physics import load_opsd_profile


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--captions-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--base-checkpoint", type=Path, default=None)
    p.add_argument("--max-captions", type=int, default=None)
    p.add_argument("--batch-captions", type=int, help="Maximum new rollouts in this process before returning")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--followups", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.batch_captions is not None and args.batch_captions < 1:
        p.error("--batch-captions must be positive")

    if args.out.exists() and not args.resume:
        raise FileExistsError(f"Use --resume for {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    cases = json.loads(args.captions_file.read_text())["cases"]
    if args.max_captions is not None:
        cases = cases[: args.max_captions]

    cfg = InferenceConfig(
        root_width=4,
        step_width=args.width,
        lookahead_drafts=args.followups,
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

    pending = [
        c for c in cases
        if not (runs_dir / f"{c['id']}.json").is_file()
        or not (runs_dir / f"{c['id']}_steps.jsonl").is_file()
    ]
    batch = pending[:args.batch_captions]
    if batch:
        model, tok = load_base_model(args.model_size, merged_checkpoint=args.base_checkpoint)
        proposer = make_model_proposer(model, tok, compute_logps=True)
        model_label = str(args.base_checkpoint or f"BrickNet-{args.model_size}-SFT")
        for idx, case in enumerate(batch, 1):
            _, rec, step_rows = generate_opsd(
                case["caption"],
                proposer,
                tokenizer=tok,
                cfg=cfg,
                reward_cfg=reward_cfg,
                profile=profile,
                resources=DEFAULT_RESOURCES,
                rescue_helper=rescue,
                seed=args.seed + args.round,
                family=case["family"],
                stratum=case.get("stratum", ""),
                model_name=model_label,
                round_idx=args.round,
            )
            run_path = runs_dir / f"{case['id']}.json"
            steps_path = runs_dir / f"{case['id']}_steps.jsonl"
            steps_tmp = steps_path.with_suffix(".tmp")
            steps_tmp.write_text("".join(json.dumps(s) + "\n" for s in step_rows))
            steps_tmp.replace(steps_path)
            run_tmp = run_path.with_suffix(".tmp")
            run_tmp.write_text(json.dumps(rec) + "\n")
            run_tmp.replace(run_path)
            if idx % 25 == 0 or idx == len(batch):
                done = len(cases) - len(pending) + idx
                print(f"[collect r{args.round}] {done}/{len(cases)} ({case['id']} depth={rec['depth']} stop={rec['stop']} {rec['seconds']:.1f}s)", flush=True)
        if len(batch) < len(pending):
            (args.out / "collection_summary.json").unlink(missing_ok=True)
            print(f"[collect r{args.round}] Restarting worker after {len(batch)} rollouts", flush=True)
            return
        del proposer, model
        gc.collect()
        torch.cuda.empty_cache()

    # Split families deterministically into train/val steps JSONL
    families = sorted({c["family"] for c in cases})
    n_val = max(1, int(round(len(families) * args.val_fraction)))
    val_fams = set(families[:n_val])

    train_steps_path = args.out / "train_steps.jsonl"
    val_steps_path = args.out / "val_steps.jsonl"
    n_train = n_val_rows = 0
    label_counts = Counter()
    stops = Counter()
    total_sec = 0.0
    total_depth = 0

    with train_steps_path.open("w") as ftr, val_steps_path.open("w") as fva:
        for c in cases:
            rec = json.loads((runs_dir / f"{c['id']}.json").read_text())
            stops[rec["stop"]] += 1
            total_sec += rec["seconds"]
            total_depth += rec["depth"]
            sp = runs_dir / f"{c['id']}_steps.jsonl"
            target = fva if c["family"] in val_fams else ftr
            with sp.open() as source:
                for line in source:
                    row = json.loads(line)
                    for m in row.get("tried_moves", []):
                        label_counts[m["label"]] += 1
                    target.write(line)
                    if c["family"] in val_fams:
                        n_val_rows += 1
                    else:
                        n_train += 1

    mean_sec = total_sec / max(1, len(cases))
    summary = {
        "round": args.round,
        "captions": len(cases),
        "train_step_rows": n_train,
        "val_step_rows": n_val_rows,
        "label_counts": dict(label_counts),
        "stops": dict(stops),
        "mean_depth": total_depth / max(1, len(cases)),
        "mean_seconds": mean_sec,
        "projected_5000_hours": mean_sec * 5000.0 / 3600.0,
    }
    summary_path = args.out / "collection_summary.json"
    summary_tmp = summary_path.with_suffix(".tmp")
    summary_tmp.write_text(json.dumps(summary, indent=2) + "\n")
    summary_tmp.replace(summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Train one PhysBrick-OPSD (or baseline) LoRA round and merge into base (Pages 6-7)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from e2brick_plus.opsd.config import RewardConfig, TrainConfig
from e2brick_plus.opsd.trainer import train_opsd_round

GT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a1/gt_complete_rows_opsd.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("opsd", "winner_sft", "opsd_no_dead_end", "opsd_in_context"), default="opsd")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--train-steps", type=Path, required=True)
    p.add_argument("--val-steps", type=Path, default=None)
    p.add_argument("--gt-jsonl", type=Path, default=GT_DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--base-checkpoint", type=Path, default=None)
    p.add_argument("--round1-base-checkpoint", type=Path, default=None)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--dead-end-reward", type=float, default=-2.0)
    p.add_argument("--lambda-gt", type=float, default=0.1)
    p.add_argument("--lambda-r1-kl", type=float, default=0.0)
    p.add_argument("--batch-states", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = TrainConfig(
        model_size=args.model_size,
        load_in_4bit=args.load_in_4bit,
        lr=args.lr,
        min_lr=args.lr * 0.1,
        beta=args.beta,
        lambda_gt=args.lambda_gt,
        lambda_r1_kl=args.lambda_r1_kl,
        updates_per_round=args.updates,
        warmup_updates=max(1, args.updates // 10),
        batch_states=args.batch_states,
        val_interval=max(1, min(25, args.updates // 3)),
        seed=args.seed,
        arm=args.arm,
    )
    reward_cfg = RewardConfig(beta=args.beta, dead_end=args.dead_end_reward)
    fit = train_opsd_round(
        args.train_steps,
        args.val_steps,
        args.gt_jsonl,
        cfg,
        reward_cfg,
        args.out,
        base_checkpoint=args.base_checkpoint,
        round_idx=args.round,
        round1_base_checkpoint=args.round1_base_checkpoint,
        resume=args.resume,
    )
    print(json.dumps({k: fit[k] for k in ("round", "arm", "train_states", "final", "parity_a4", "seconds")}, indent=2))


if __name__ == "__main__":
    main()

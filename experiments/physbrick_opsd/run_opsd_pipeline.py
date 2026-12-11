"""End-to-end multi-round PhysBrick-OPSD orchestrator with DEV early-stopping (Pages 5-6)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from time import sleep

OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/pipeline")


def _memory_shortage(headroom_gib: float, full_stall_limit_pct: float = 10.0) -> str | None:
    if headroom_gib == 0:
        return None
    with Path("/proc/meminfo").open() as source:
        available_gib = int(next(line for line in source if line.startswith("MemAvailable:")).split()[1]) / 1024**2
    if available_gib < headroom_gib:
        return f"{available_gib:.1f} GiB RAM available (target {headroom_gib:g} GiB)"
    with Path("/proc/pressure/memory").open() as source:
        full_stall_pct = float(next(line for line in source if line.startswith("full ")).split()[1].split("=")[1])
    if full_stall_pct > full_stall_limit_pct:
        return f"system-wide full memory stalls at {full_stall_pct:.1f}% over 10 seconds"
    return None


def _run(cmd: list[str], headroom_gib: float = 0, *, yield_collection: bool = False) -> None:
    # The collector uses about 4 GiB after startup, so leave room for its allocation.
    launch_headroom_gib = headroom_gib + 4 if headroom_gib > 0 and yield_collection else headroom_gib
    if reason := _memory_shortage(launch_headroom_gib):
        print(f"[pipeline] Waiting for memory headroom ({reason})", flush=True)
        while _memory_shortage(launch_headroom_gib):
            sleep(15)
        print("[pipeline] Memory pressure cleared", flush=True)
    print("+", " ".join(cmd), flush=True)
    command = ["bash", "experiments/physbrick_opsd/run.sh", *cmd]
    if not yield_collection or headroom_gib == 0:
        subprocess.run(command, check=True)
        return
    with subprocess.Popen(command) as worker:
        while True:
            try:
                code = worker.wait(timeout=3)
                if code:
                    raise subprocess.CalledProcessError(code, command)
                return
            except subprocess.TimeoutExpired:
                if reason := _memory_shortage(headroom_gib, full_stall_limit_pct=30.0):
                    print(f"[pipeline] Recycling collector to release RAM ({reason})", flush=True)
                    worker.terminate()
                    try:
                        worker.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                    return


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--cohorts-dir", type=Path, default=Path("outputs/thesis_physics/physbrick_opsd_20261209/cohorts"))
    p.add_argument("--gt-jsonl", type=Path, default=Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a1/gt_complete_rows_opsd.jsonl"))
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--arm", choices=("opsd", "opsd_no_dead_end"), default="opsd")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-captions", type=int, default=5000)
    p.add_argument("--collect-batch-captions", type=int, default=250)
    p.add_argument("--memory-headroom-gib", type=float, default=0)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--followups", type=int, default=2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--dead-end-reward", type=float, default=-2.0)
    p.add_argument("--lambda-gt", type=float, default=0.1)
    p.add_argument("--dev-max-cases", type=int, default=50)
    p.add_argument("--dev-float32", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.collect_batch_captions < 1:
        p.error("--collect-batch-captions must be positive")
    if args.memory_headroom_gib < 0:
        p.error("--memory-headroom-gib cannot be negative")

    args.out.mkdir(parents=True, exist_ok=True)
    base_ckpt: Path | None = None
    prev_stall: float | None = None
    round_ckpts: dict[int, Path] = {}
    stall_by_round: dict[int, float] = {}

    for r in range(1, args.rounds + 1):
        r_dir = args.out / f"round_{r}"
        cap_file = args.cohorts_dir / f"train_round_{r}_captions.json"
        collect_dir = r_dir / "collect"
        train_dir = r_dir / "train_opsd"
        dev_dir = r_dir / "dev_eval"

        collect_cmd = [
            "experiments/physbrick_opsd/collect_round.py",
            "--round", str(r),
            "--captions-file", str(cap_file),
            "--out", str(collect_dir),
            "--model-size", args.model_size,
            "--followups", str(args.followups),
            "--batch-captions", str(args.collect_batch_captions),
        ]
        if base_ckpt is not None:
            collect_cmd.extend(["--base-checkpoint", str(base_ckpt)])
        if args.max_captions is not None:
            collect_cmd.extend(["--max-captions", str(args.max_captions)])
        if args.resume:
            collect_cmd.append("--resume")
        _run(collect_cmd, args.memory_headroom_gib, yield_collection=True)
        if not args.resume:
            collect_cmd.append("--resume")
        while not (collect_dir / "collection_summary.json").is_file():
            _run(collect_cmd, args.memory_headroom_gib, yield_collection=True)

        train_cmd = [
            "experiments/physbrick_opsd/train_round.py",
            "--arm", args.arm,
            "--round", str(r),
            "--train-steps", str(collect_dir / "train_steps.jsonl"),
            "--val-steps", str(collect_dir / "val_steps.jsonl"),
            "--gt-jsonl", str(args.gt_jsonl),
            "--out", str(train_dir),
            "--model-size", args.model_size,
            "--updates", str(args.updates),
            "--beta", str(args.beta),
            "--dead-end-reward", str(args.dead_end_reward),
            "--lambda-gt", str(args.lambda_gt),
        ]
        if base_ckpt is not None:
            train_cmd.extend(["--base-checkpoint", str(base_ckpt)])
        if args.resume:
            train_cmd.append("--resume")
        _run(train_cmd, args.memory_headroom_gib)
        fit = json.loads((train_dir / "fit.json").read_text())
        if fit["arm"] != args.arm or fit["final"]["update"] != args.updates or not fit["parity_a4"]["passed"]:
            raise ValueError(f"Checkpoint does not match the selected training arm and update count: {train_dir}")

        merged_ckpt = train_dir / "merged"

        # Train winner_sft on Round 1 data for matched baseline
        if r == 1:
            sft_dir = r_dir / "train_winner_sft"
            sft_cmd = [
                "experiments/physbrick_opsd/train_round.py",
                "--arm", "winner_sft",
                "--round", "1",
                "--train-steps", str(collect_dir / "train_steps.jsonl"),
                "--val-steps", str(collect_dir / "val_steps.jsonl"),
                "--gt-jsonl", str(args.gt_jsonl),
                "--out", str(sft_dir),
                "--model-size", args.model_size,
                "--updates", str(args.updates),
                "--lambda-gt", str(args.lambda_gt),
            ]
            if args.resume:
                sft_cmd.append("--resume")
            _run(sft_cmd, args.memory_headroom_gib)

        # DEV evaluation for early stopping on stall rate
        eval_cmd = [
            "experiments/physbrick_opsd/eval_suite.py",
            "--out", str(dev_dir),
            "--model-size", args.model_size,
            "--max-cases", str(args.dev_max_cases),
            "--arms", f"opsd_r{r}:{args.arm}:{merged_ckpt}",
        ]
        if args.resume:
            eval_cmd.append("--resume")
        if args.dev_float32:
            eval_cmd.append("--float32")
        _run(eval_cmd, args.memory_headroom_gib)

        dev_res = json.loads((dev_dir / "results.json").read_text())
        stall = dev_res["arms"][f"opsd_r{r}"]["stall"]
        round_ckpts[r] = merged_ckpt
        stall_by_round[r] = stall
        print(f"[pipeline] Round {r} DEV stall_rate={stall:.4f} (prev={prev_stall})", flush=True)
        stalled = prev_stall is not None and stall >= prev_stall
        stop = "dev_stall_plateau" if stalled else "round_limit" if r == args.rounds else None
        summary = args.out / "pipeline_summary.json"
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "arm": args.arm,
            "rounds_completed": len(round_ckpts),
            "checkpoints": {str(k): str(v) for k, v in round_ckpts.items()},
            "dev_stall_by_round": stall_by_round,
            "stop": stop,
        }, indent=2) + "\n")
        tmp.replace(summary)
        if stalled:
            print(f"[pipeline] Early stopping at round {r}: DEV stall rate stopped falling.", flush=True)
            break
        prev_stall = stall
        base_ckpt = merged_ckpt

if __name__ == "__main__":
    main()

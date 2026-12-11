"""Run the 0.6B training pilot, DEV selection, and multi-round PhysBrick-OPSD campaign."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from shutil import copytree


EXPERIMENT = Path("experiments/physbrick_opsd")
OUT = Path("outputs/thesis_physics/physbrick_opsd_20261209")
PILOT = OUT / "pilot_e2e"
CAMPAIGN = OUT / "pipeline"
SEALED = OUT / "cohorts/test_cohort_SEALED.json"
PILOT_ARMS = {
    "winner_sft": ("winner_sft", "train_winner_sft"),
    "opsd_pilot": ("opsd", "train_opsd"),
    "opsd_node_pilot": ("opsd_no_dead_end", "train_opsd_node"),
}
BASE_ARMS = ["base:base:none", "dpop_mixed_mid:dpop_mixed_mid:none", "geom_only_base:geom_only_base:none"]
SELECTION_RULE = "Highest mean all-run checked VQA (8 views), then lowest stall rate, then no dead-end penalty."


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def status(stage: str, **details) -> None:
    receipt = {"stage": stage, "updated": datetime.now().astimezone().isoformat(), **details}
    save(OUT / "training_campaign_status.json", receipt)
    print(json.dumps(receipt), flush=True)


def run(*args: str | Path) -> None:
    cmd = ["bash", str(EXPERIMENT / "run.sh"), *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def verify_frozen_inputs() -> None:
    assert SEALED.stat().st_mode & 0o777 == 0o400, "Unexpected sealed cohort permissions"
    run("-m", "pytest", "-q", "tests/test_physbrick_opsd.py::test_frozen_week3_manifest_unchanged")


def evaluate(out: Path, cases: int, arms: list[str], anchors: list[str]) -> dict:
    result = out / "results.json"
    if any(not (out / file).is_file() for file in ("results.json", "rows.jsonl", "REPORT.md")):
        run(EXPERIMENT / "eval_suite.py", "--out", out, "--max-cases", str(cases), "--seeds", "0", "1", "--float32",
            "--arms", *arms, "--contrast-anchors", *anchors, "--resume")
    panel = read(result)
    if panel["cases"] != cases or panel["seeds"] != [0, 1] or not panel["float32_decoder"] or set(panel["arms"]) != {a.split(":")[0] for a in arms}:
        raise ValueError(f"Unexpected DEV panel in {result}")
    if any(s["n_runs"] != 2 * cases for s in panel["arms"].values()):
        raise ValueError(f"Unpaired DEV panel in {result}")
    return panel


def main() -> None:
    verify_frozen_inputs()
    PILOT.mkdir(parents=True, exist_ok=True)
    collect = PILOT / "collect"
    status("pilot_collection", target_captions=100)
    if not (collect / "collection_summary.json").is_file():
        run(EXPERIMENT / "collect_round.py", "--round", "1", "--captions-file",
            OUT / "cohorts/train_round_1_captions.json", "--out", collect,
            "--max-captions", "100", "--followups", "4", "--resume")
    summary = read(collect / "collection_summary.json")
    if summary["captions"] != 100 or not summary["train_step_rows"] or not summary["val_step_rows"]:
        raise ValueError("Incomplete pilot rollouts")

    arms = []
    for name, (kind, folder) in PILOT_ARMS.items():
        status("pilot_fit", arm=kind, updates=60)
        fit_dir = PILOT / folder
        reward_flags = ["--dead-end-reward", "-1.0"] if kind == "opsd" else []
        run(EXPERIMENT / "train_round.py", "--arm", kind, "--round", "1", "--updates", "60",
            *reward_flags, "--train-steps", collect / "train_steps.jsonl",
            "--val-steps", collect / "val_steps.jsonl", "--out", fit_dir, "--resume")
        fit = read(fit_dir / "fit.json")
        if fit["arm"] != kind or fit["final"]["update"] != 60 or not fit["parity_a4"]["passed"]:
            raise ValueError(f"Pilot fit or merge verification failed in {fit_dir}")
        arms.append(f"{name}:{kind}:{fit_dir / 'merged'}")

    status("pilot_dev", families=10, seeds=[0, 1])
    quick_dev = PILOT / "dev_eval"
    anchors = ["winner_sft", "base", "opsd_node_pilot"]
    evaluate(quick_dev, 10, [*BASE_ARMS, *arms], anchors)

    status("dev_selection", families=50, seeds=[0, 1], rule=SELECTION_RULE)
    dev = PILOT / "dev_selection"
    for name in PILOT_ARMS:
        copytree(quick_dev / "runs" / name, dev / "runs" / name, dirs_exist_ok=True)
    panel = evaluate(dev, 50, arms, anchors)
    scores = panel["arms"]
    plus, node = scores["opsd_pilot"], scores["opsd_node_pilot"]
    use_penalty = (plus["checked_vqa_8v"], -plus["stall"]) > (node["checked_vqa_8v"], -node["stall"])
    selected = "opsd" if use_penalty else "opsd_no_dead_end"
    decision = {
        "selected": selected,
        "rule": SELECTION_RULE,
        "dev_results": str(dev / "results.json"),
        "softened_minus_no_dead_end": panel["contrasts"]["opsd_pilot minus opsd_node_pilot"]["all_runs"],
        "point_scores": {arm: {m: scores[arm][m] for m in ("checked_vqa_8v", "stall")} for arm in scores},
    }
    save(PILOT / "selection.json", decision)

    status("multi_round", arm=selected, target_captions_per_round=5000, max_rounds=3, updates=150)
    # Round 1 uses the same schedule prefix, base policy and collection settings as the pilot.
    copytree(collect / "runs", CAMPAIGN / "round_1/collect/runs", dirs_exist_ok=True)
    run(EXPERIMENT / "run_opsd_pipeline.py", "--out", CAMPAIGN, "--model-size", "0.6b",
        "--arm", selected, "--rounds", "3", "--max-captions", "5000", "--updates", "150",
        "--followups", "4", "--dead-end-reward", "-1.0", "--dev-float32",
        "--collect-batch-captions", "50", "--memory-headroom-gib", "8", "--resume")
    campaign = read(CAMPAIGN / "pipeline_summary.json")
    if not campaign["stop"] or campaign["arm"] != selected:
        raise ValueError("Multi-round pipeline did not reach its stopping condition")

    status("campaign_dev", arm=selected, rounds_completed=campaign["rounds_completed"])
    final_dev = CAMPAIGN / "paired_dev"
    winner = CAMPAIGN / "round_1/train_winner_sft/merged"
    final_arms = [*BASE_ARMS, f"winner_sft:winner_sft:{winner}"]
    for spec in BASE_ARMS:
        name = spec.split(":")[0]
        copytree(quick_dev / "runs" / name, final_dev / "runs" / name, dirs_exist_ok=True)
    for number, checkpoint in campaign["checkpoints"].items():
        name = f"opsd_r{number}"
        round_dir = CAMPAIGN / f"round_{number}"
        if read(round_dir / "collect/collection_summary.json")["captions"] != 5000:
            raise ValueError(f"Incomplete collection in {round_dir}")
        copytree(round_dir / "dev_eval/runs" / name, final_dev / "runs" / name, dirs_exist_ok=True)
        final_arms.append(f"{name}:{selected}:{checkpoint}")
    evaluate(final_dev, 50, final_arms, ["winner_sft", "base", "opsd_r1"])
    verify_frozen_inputs()
    status("complete", arm=selected, rounds_completed=campaign["rounds_completed"], stop=campaign["stop"],
           results=str(final_dev / "results.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        receipt = OUT / "training_campaign_status.json"
        status("failed", failed_stage=read(receipt).get("stage") if receipt.is_file() else None, error=str(exc))
        raise

"""Audit A1: Re-run Stage 2.0b on the frozen 1,500 TRAIN families under OPSD environment fixes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bricknet
from bricknet.graph import sample_tree
from bricknet.tree import serialize_tree

from attachments import graphs
from procedure_model import steps
from stage11_enroll import Registry
from e2brick_plus.opsd.config import FRAMES
from e2brick_plus.opsd.models import _resolve_repo_path
from e2brick_plus.opsd.physics import load_opsd_profile, replay_opsd
from e2brick_plus.opsd.prompts import stable_boundary

HARVEST_COHORT = Path("outputs/thesis_physics/physbrick_week2_run_20261208/stage20_base/harvest_cohort.json")
OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a1")
BASELINE_PASS = 406  # out of 1500 (27.1%)


def _verify_one(args_tuple):
    family, graph = args_tuple
    profile = load_opsd_profile()
    programs_by_root: list[tuple[int, str, list[str]]] = []
    seen_progs: set[str] = set()
    failures = Counter()

    for root in sorted(graph.components[0]):
        try:
            program = serialize_tree(sample_tree(graph, method="bfs", seed=root))
        except (IndexError, KeyError, ValueError):
            failures["serialization"] += 1
            continue
        if program in seen_progs:
            failures["duplicate_program"] += 1
            continue
        seen_progs.add(program)
        if bricknet.parse_sample(program).error is not None:
            failures["parse"] += 1
            continue
        actions = list(steps(program))
        if len(actions) != len(graph.part_ids):
            failures["incomplete_source_tree"] += 1
            continue
        programs_by_root.append((int(root), program, actions))

    attempts = 0
    saw_uncertain_only = False
    for frame in FRAMES:
        for root, program, actions in programs_by_root:
            attempts += 1
            state, receipts = replay_opsd(program, frame, profile=profile, mechanics=True)
            if state is not None:
                return {
                    "family": family,
                    "verdict": "PASS",
                    "identity_pass": (frame == "identity"),
                    "winning_frame": frame,
                    "bfs_root": root,
                    "attempts": attempts,
                    "failures": dict(failures),
                    "actions": actions,
                }
            last = receipts[-1]
            ld = last.get("load")
            if ld:
                if ld.get("opsd_category") == "uncertain":
                    saw_uncertain_only = True
                reason = f"{ld['status']}/{ld.get('opsd_category')}/{ld.get('opsd_reason', ld['reason'])}"
            else:
                reason = last["geometry"]
            failures[reason] += 1

    return {
        "family": family,
        "verdict": "NO_PASSING_ROOT",
        "identity_pass": False,
        "winning_frame": None,
        "bfs_root": None,
        "saw_uncertain_only": saw_uncertain_only,
        "attempts": attempts,
        "failures": dict(failures),
        "actions": [],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cohort = json.loads(HARVEST_COHORT.read_text())["cases"]
    families = [row["family"] for row in cohort]
    captions = {row["family"]: row["caption"] for row in cohort}

    registry = Registry()
    sources = [(f, g) for (_, g), f in zip(graphs((registry.rows[g] for g in families), registry.arrays), families)]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, res in enumerate(pool.map(_verify_one, sources, chunksize=8), 1):
            if idx % 200 == 0:
                print(f"A1 replayed {idx}/{len(families)}", flush=True)
            results.append(res)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_resolve_repo_path("Qwen/Qwen3-0.6B"), local_files_only=True)
    gt_rows = []
    boundary_drops = 0
    for r in results:
        if r["verdict"] != "PASS":
            continue
        fam = r["family"]
        cap = captions[fam]
        frame = r["winning_frame"]
        prefix = ""
        for act in r["actions"]:
            if stable_boundary(tok, prefix, act):
                gt_rows.append({
                    "family": fam,
                    "caption": cap,
                    "frame": frame,
                    "prefix": prefix,
                    "target": act,
                    "kind": "gt_step",
                    "is_eos": False,
                })
            else:
                boundary_drops += 1
            prefix += act
        gt_rows.append({
            "family": fam,
            "caption": cap,
            "frame": frame,
            "prefix": prefix,
            "target": "",
            "kind": "gt_eos",
            "is_eos": True,
        })

    gt_path = args.out / "gt_complete_rows_opsd.jsonl"
    gt_path.write_text("".join(json.dumps(r) + "\n" for r in gt_rows))

    n_id = sum(bool(r["identity_pass"]) for r in results)
    n_4f = sum(r["verdict"] == "PASS" for r in results)
    n_4f_or_unc = sum(r["verdict"] == "PASS" or bool(r.get("saw_uncertain_only")) for r in results)
    frame_counts = Counter(r["winning_frame"] for r in results if r["verdict"] == "PASS")
    root_failures = Counter()
    for r in results:
        root_failures.update(r["failures"])

    id_rate = n_id / len(results)
    four_rate = n_4f / len(results)
    unc_rate = n_4f_or_unc / len(results)
    baseline_rate = BASELINE_PASS / len(results)

    summary = {
        "total_families": len(results),
        "baseline_pass": BASELINE_PASS,
        "baseline_pass_rate": baseline_rate,
        "identity_only_pass": n_id,
        "identity_only_pass_rate": id_rate,
        "four_frame_pass": n_4f,
        "four_frame_pass_rate": four_rate,
        "four_frame_pass_or_uncertain": n_4f_or_unc,
        "four_frame_pass_or_uncertain_rate": unc_rate,
        "winning_frames": dict(frame_counts),
        "gain_4f_pp": (four_rate - baseline_rate) * 100.0,
        "roots_considered": sum(r["attempts"] for r in results),
        "gt_step_rows": sum(r["kind"] == "gt_step" for r in gt_rows),
        "gt_eos_rows": sum(r["kind"] == "gt_eos" for r in gt_rows),
        "boundary_drops": boundary_drops,
        "top_root_failures": dict(root_failures.most_common(20)),
        "go": four_rate >= 0.45,
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "per_family.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "actions"} for r in results], indent=2
    ) + "\n")

    report = [
        "# Audit A1 · Stage 2.0b Environment Check (Re-seating + 4 Frames + Holding Torque + Mass v3)",
        f"Replayed all **{len(results):,}** frozen TRAIN families from Stage 2.0b under the OPSD environment.",
        f"- **Baseline (identity fixed floor, v2 mass, no holding torque):** {BASELINE_PASS}/{len(results)} (**{baseline_rate:.1%}**)",
        f"- **OPSD identity-only BFS:** {n_id}/{len(results)} (**{id_rate:.1%}**)",
        f"- **OPSD 4-frame BFS (`identity, x90, x180, x270`):** **{n_4f}/{len(results)}** (**{four_rate:.1%}**, +{summary['gain_4f_pp']:.1f} pp)",
        f"- **OPSD 4-frame strict PASS or freed-axis `Uncertain`:** {n_4f_or_unc}/{len(results)} (**{unc_rate:.1%}**)",
        f"- **Winning frames:** {dict(frame_counts)}",
        f"- **Verified GT anchor rows:** {summary['gt_step_rows']:,} step rows + {summary['gt_eos_rows']:,} EOS rows (`boundary_drops={boundary_drops}`)",
        f"- **Top remaining root failures:** {dict(root_failures.most_common(10))}",
        f"- **Overall A1 Verdict:** **{'GO' if summary['go'] else 'NO-GO'}**",
    ]
    (args.out / "REPORT.md").write_text("\n\n".join(report) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "top_root_failures"}, indent=2))


if __name__ == "__main__":
    main()

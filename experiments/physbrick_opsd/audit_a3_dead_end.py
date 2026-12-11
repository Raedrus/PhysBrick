"""Audit A3: Re-check 200 Dead-end moves with 8 follow-ups + full catalogue search."""
from __future__ import annotations

import argparse
import gc
import json
import random
from itertools import islice
from pathlib import Path

import torch

from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.geometry import AssemblyState, DEFAULT_RESOURCES, realize_reseated
from e2brick_plus.opsd.models import load_base_model, sample_proposals_with_logps
from e2brick_plus.opsd.physics import load_opsd_profile, opsd_check

PILOT_STEPS_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/category_pilot/pilot_steps.jsonl")
OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a3")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-steps", type=Path, default=PILOT_STEPS_DEFAULT)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--max-cases", type=int, default=200)
    p.add_argument("--catalogue-cap", type=int, default=64)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dead_cases = []
    for line in args.pilot_steps.open():
        row = json.loads(line)
        if not row.get("frame"):
            continue
        for m in row.get("tried_moves", []):
            if m.get("label") == "dead_end" and not m.get("is_eos"):
                dead_cases.append({
                    "family": row["family"],
                    "caption": row["caption"],
                    "frame": row["frame"],
                    "depth": row["depth"],
                    "prefix": row["prefix"],
                    "action": m["action"],
                })

    rng = random.Random(20261209)
    if len(dead_cases) > args.max_cases:
        dead_cases = rng.sample(dead_cases, args.max_cases)

    model, tok = load_base_model("0.6b")
    profile = load_opsd_profile()
    rescue = CatalogueRescue(resources=DEFAULT_RESOURCES)

    stayed_dead = 0
    rescued_by_8_drafts = 0
    rescued_by_catalogue = 0
    evaluated = 0
    rows_out = []

    for idx, item in enumerate(dead_cases, 1):
        state = AssemblyState()
        from experiments.assembly_experience.procedure_model import steps

        ok = True
        for act in steps(item["prefix"] + item["action"]):
            state, reason = realize_reseated(state, act, item["frame"], DEFAULT_RESOURCES)
            if state is None:
                ok = False
                break
        if not ok:
            continue
        evaluated += 1

        # 8 follow-ups from BrickNet-0.6B-SFT
        drafts = sample_proposals_with_logps(
            model,
            tok,
            item["caption"],
            item["frame"],
            state.text,
            20261209 + idx,
            width=8,
            depth=state.depth,
            compute_logps=False,
        )
        found_draft = False
        decls = []
        seen_decls = set()
        for d in drafts:
            act = d["text"]
            if not d["complete"] or d["eos"]:
                continue
            decl = act.splitlines()[0] + "\n"
            if decl not in seen_decls:
                seen_decls.add(decl)
                decls.append(decl)
            nxt, reason = realize_reseated(state, act, item["frame"], DEFAULT_RESOURCES)
            if nxt is not None:
                ld = opsd_check(nxt.graph, profile=profile, resources=DEFAULT_RESOURCES)
                if ld["status"] == "PASS":
                    found_draft = True
                    break

        found_cat = False
        if not found_draft:
            per_decl = max(8, args.catalogue_cap // max(1, len(decls)))
            for decl in decls:
                if found_cat:
                    break
                for act in islice(rescue.candidate_actions(state, decl), per_decl):
                    nxt, reason = realize_reseated(state, act, item["frame"], DEFAULT_RESOURCES)
                    if nxt is not None:
                        ld = opsd_check(nxt.graph, profile=profile, resources=DEFAULT_RESOURCES)
                        if ld["status"] == "PASS":
                            found_cat = True
                            break

        if found_draft:
            rescued_by_8_drafts += 1
            disposition = "rescued_8_drafts"
        elif found_cat:
            rescued_by_catalogue += 1
            disposition = "rescued_catalogue"
        else:
            stayed_dead += 1
            disposition = "confirmed_dead_end"

        rows_out.append({**item, "disposition": disposition})
        if idx % 25 == 0 or idx == len(dead_cases):
            print(f"A3 {idx}/{len(dead_cases)} stayed_dead={stayed_dead}/{evaluated}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    precision = stayed_dead / max(1, evaluated)
    summary = {
        "available_dead_ends": len(dead_cases),
        "evaluated": evaluated,
        "stayed_dead": stayed_dead,
        "rescued_by_8_drafts": rescued_by_8_drafts,
        "rescued_by_catalogue": rescued_by_catalogue,
        "dead_end_precision": precision,
        "go": precision >= 0.50 and evaluated >= 20,
    }
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_out))
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "REPORT.md").write_text(
        "# Audit A3 · Dead-End Precision\n\n"
        f"Re-checked **{evaluated}** moves labeled `Dead end` (under 2 follow-ups) using **8 follow-up drafts + full catalogue search**.\n\n"
        f"- **Confirmed true dead ends:** {stayed_dead}/{evaluated} (**{precision:.1%}**)\n"
        f"- **Rescued by 8 drafts:** {rescued_by_8_drafts}\n"
        f"- **Rescued by catalogue search:** {rescued_by_catalogue}\n"
        f"- **Verdict:** **{'GO' if summary['go'] else 'NO-GO'}**\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

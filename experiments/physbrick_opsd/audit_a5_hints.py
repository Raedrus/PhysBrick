"""Audit A5 (extension only): Test whether in-prompt safe-move hints raise safe move probability."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from e2brick_plus.opsd.models import load_base_model, score_sequence_token_logps
from e2brick_plus.opsd.prompts import build_prompt_ids, encode_action_ids

PILOT_STEPS_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/category_pilot/pilot_steps.jsonl")
OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a5")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-steps", type=Path, default=PILOT_STEPS_DEFAULT)
    p.add_argument("--model-size", default="0.6b")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--max-states", type=int, default=100)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    # Select states that have >=1 safe move AND >=1 fail/dead_end move
    candidates = []
    for line in args.pilot_steps.open():
        row = json.loads(line)
        if not row.get("frame"):
            continue
        safes = [m for m in row["tried_moves"] if m["label"] == "safe" and not m["is_eos"]]
        bads = [m for m in row["tried_moves"] if m["label"] in ("fail", "dead_end") and not m["is_eos"]]
        if safes and bads:
            candidates.append((row, safes, bads))
        if len(candidates) >= args.max_states:
            break

    model, tok = load_base_model(args.model_size)
    safe_lifts = []
    bad_lifts = []
    margin_lifts = []
    for row, safes, bads in candidates:
        safe_texts = [m["action"] for m in safes]
        base_prompt = build_prompt_ids(tok, row["caption"], row["frame"], row["prefix"])
        hint_prompt = build_prompt_ids(tok, row["caption"], row["frame"], row["prefix"], safe_actions=safe_texts)

        s_toks = encode_action_ids(tok, safes[0]["action"])
        b_toks = encode_action_ids(tok, bads[0]["action"])

        s_base = sum(score_sequence_token_logps(model, base_prompt, s_toks))
        s_hint = sum(score_sequence_token_logps(model, hint_prompt, s_toks))
        b_base = sum(score_sequence_token_logps(model, base_prompt, b_toks))
        b_hint = sum(score_sequence_token_logps(model, hint_prompt, b_toks))

        safe_lifts.append(s_hint - s_base)
        bad_lifts.append(b_hint - b_base)
        margin_lifts.append((s_hint - b_hint) - (s_base - b_base))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    mean_safe_lift = float(np.mean(safe_lifts)) if safe_lifts else 0.0
    mean_bad_lift = float(np.mean(bad_lifts)) if bad_lifts else 0.0
    mean_margin_lift = float(np.mean(margin_lifts)) if margin_lifts else 0.0
    frac_positive = float(np.mean([x > 0 for x in safe_lifts])) if safe_lifts else 0.0

    summary = {
        "model_size": args.model_size,
        "states_evaluated": len(candidates),
        "mean_safe_logp_lift": mean_safe_lift,
        "mean_bad_logp_lift": mean_bad_lift,
        "mean_margin_lift": mean_margin_lift,
        "frac_safe_prob_increased": frac_positive,
        "pass_extension": mean_safe_lift > 0.5 and mean_margin_lift > 0.5 and frac_positive >= 0.70,
    }
    (args.out / f"results_{args.model_size}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / f"REPORT_{args.model_size}.md").write_text(
        f"# Audit A5 · In-Prompt Hint Test ({args.model_size})\n\n"
        f"- States tested: **{len(candidates)}**\n"
        f"- Mean `log P(safe)` lift: **{mean_safe_lift:+.4f}** (increased on {frac_positive:.1%} of states)\n"
        f"- Mean `log P(bad)` lift: **{mean_bad_lift:+.4f}**\n"
        f"- Mean `(safe - fail/dead_end)` margin lift: **{mean_margin_lift:+.4f}**\n"
        f"- **Extension Verdict:** **{'PASS (try in-context teacher)' if summary['pass_extension'] else 'SKIP (keep output-tilted teacher)'}**\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

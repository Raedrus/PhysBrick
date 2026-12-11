"""Audit A2: Measure teacher KL(pi_T || pi_ref) and signal share on 500 states (pilot & Week 2)."""
from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from e2brick_plus.opsd.config import RewardConfig
from e2brick_plus.opsd.models import load_base_model, score_sequence_token_logps
from e2brick_plus.opsd.prompts import build_prompt_ids, encode_action_ids, stable_boundary
from e2brick_plus.opsd.rewards import label_move
from e2brick_plus.opsd.teacher import CheckedMove, build_teacher_trie

PILOT_STEPS_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/category_pilot/pilot_steps.jsonl")
W2_PAIRS_DEFAULT = Path("outputs/thesis_physics/physbrick_week2_run_20261208/stage21_harvest/train_pairs.jsonl")
OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a2")


def _analyze_pilot_steps(steps_path: Path, reward_cfg: RewardConfig, max_states: int = 500) -> dict:
    rows = [json.loads(line) for line in steps_path.open()]
    # Filter to depth >= 1 states with complete token log-probs (and sample up to max_states)
    valid = [r for r in rows if r["depth"] >= 1 and len(r.get("tried_moves", [])) >= 1]
    rng = random.Random(20261209)
    if len(valid) > max_states:
        valid = rng.sample(valid, max_states)

    kls_exact = []
    kls_finite = []
    kls_fwd = []
    label_counts = Counter()
    states_with_fail_or_de = 0
    states_with_contrast = 0

    for row in valid:
        moves = []
        lbls = set()
        for m in row["tried_moves"]:
            toks = m.get("token_ids")
            logps = m.get("ref_token_logps")
            if not toks or not logps or len(toks) != len(logps):
                continue
            lbl = m["label"]
            rew = reward_cfg.reward_for(lbl)
            label_counts[lbl] += 1
            lbls.add(lbl)
            moves.append(CheckedMove(tuple(toks), tuple(logps), lbl, rew, m.get("action", ""), bool(m.get("is_eos"))))
        if not moves:
            continue
        if "fail" in lbls or "dead_end" in lbls:
            states_with_fail_or_de += 1
        if len(lbls) > 1 or ("safe" in lbls and ("fail" in lbls or "dead_end" in lbls)):
            states_with_contrast += 1
        trie = build_teacher_trie(moves, beta=reward_cfg.beta)
        kls_exact.append(trie.kl_teacher_ref(exact_zero_fail=True))
        kls_finite.append(trie.kl_teacher_ref(exact_zero_fail=False))
        kls_fwd.append(trie.kl_ref_teacher())

    n = len(kls_exact)
    return {
        "source": str(steps_path),
        "states_evaluated": n,
        "share_with_fail_or_dead_end": states_with_fail_or_de / max(1, n),
        "share_with_multi_label_contrast": states_with_contrast / max(1, n),
        "mean_kl_teacher_ref_exact": float(np.mean(kls_exact)) if n else 0.0,
        "median_kl_teacher_ref_exact": float(np.median(kls_exact)) if n else 0.0,
        "p90_kl_teacher_ref_exact": float(np.percentile(kls_exact, 90)) if n else 0.0,
        "mean_kl_teacher_ref_finite": float(np.mean(kls_finite)) if n else 0.0,
        "mean_kl_ref_teacher": float(np.mean(kls_fwd)) if n else 0.0,
        "label_counts": dict(label_counts),
    }


def _analyze_week2_shortcut(pairs_path: Path, reward_cfg: RewardConfig, max_states: int = 500) -> dict:
    # Group Week 2 pairs by (family, prefix) to reconstruct candidate sets at 500 states
    grouped: dict[tuple[str, str, str], dict[str, str]] = {}
    for line in pairs_path.open():
        r = json.loads(line)
        key = (r["family"], r["caption"], r["prefix"])
        bucket = grouped.setdefault(key, {})
        bucket[r["positive"]["action"]] = "safe"
        bucket[r["negative"]["action"]] = "fail"
        if len(grouped) >= max_states * 2:
            break

    items = list(grouped.items())[:max_states]
    model, tok = load_base_model("0.6b")
    kls_exact = []
    label_counts = Counter()
    for (fam, cap, prefix), act_map in items:
        prompt_ids = build_prompt_ids(tok, cap, "identity", prefix)
        moves = []
        for act, lbl in act_map.items():
            if prefix and not stable_boundary(tok, prefix, act):
                continue
            toks = encode_action_ids(tok, act)
            logps = score_sequence_token_logps(model, prompt_ids, toks)
            label_counts[lbl] += 1
            moves.append(CheckedMove(tuple(toks), tuple(logps), lbl, reward_cfg.reward_for(lbl), act, False))
        if moves:
            trie = build_teacher_trie(moves, beta=reward_cfg.beta)
            kls_exact.append(trie.kl_teacher_ref(exact_zero_fail=True))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = len(kls_exact)
    return {
        "source": str(pairs_path),
        "states_evaluated": n,
        "share_with_fail_or_dead_end": 1.0 if n else 0.0,
        "mean_kl_teacher_ref_exact": float(np.mean(kls_exact)) if n else 0.0,
        "median_kl_teacher_ref_exact": float(np.median(kls_exact)) if n else 0.0,
        "p90_kl_teacher_ref_exact": float(np.percentile(kls_exact, 90)) if n else 0.0,
        "label_counts": dict(label_counts),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-steps", type=Path, default=PILOT_STEPS_DEFAULT)
    p.add_argument("--week2-pairs", type=Path, default=W2_PAIRS_DEFAULT)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--max-states", type=int, default=500)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    reward_cfg = RewardConfig()
    summary: dict = {"beta": reward_cfg.beta}
    if args.pilot_steps.is_file():
        summary["category_pilot"] = _analyze_pilot_steps(args.pilot_steps, reward_cfg, args.max_states)
    if args.week2_pairs.is_file():
        summary["week2_shortcut"] = _analyze_week2_shortcut(args.week2_pairs, reward_cfg, args.max_states)

    pilot_res = summary.get("category_pilot") or summary.get("week2_shortcut")
    summary["go"] = bool(
        pilot_res
        and pilot_res["share_with_fail_or_dead_end"] >= 0.10
        and pilot_res["mean_kl_teacher_ref_exact"] >= 0.01
    )
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["# Audit A2 · Teacher Signal Check"]
    for name in ("category_pilot", "week2_shortcut"):
        if name in summary:
            d = summary[name]
            lines.append(
                f"## {name}\n"
                f"- States: **{d['states_evaluated']}**, share with >=1 Fail/Dead end: **{d['share_with_fail_or_dead_end']:.1%}**\n"
                f"- Mean `KL(pi_T || pi_ref)` (exact): **{d['mean_kl_teacher_ref_exact']:.4f}** (median {d['median_kl_teacher_ref_exact']:.4f}, p90 {d['p90_kl_teacher_ref_exact']:.4f})\n"
                f"- Labels: `{d['label_counts']}`"
            )
    lines.append(f"**Overall A2 Verdict:** **{'GO' if summary['go'] else 'NO-GO'}**")
    (args.out / "REPORT.md").write_text("\n\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

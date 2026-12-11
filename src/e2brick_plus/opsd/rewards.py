"""Move-level reward labeling for PhysBrick-OPSD (Page 4)."""
from __future__ import annotations

from typing import Any

from .config import RewardConfig


def lookahead_interrupted(lookahead: dict[str, Any] | None) -> bool:
    """Whether the budget ended a lookahead before it established a viable continuation."""
    if not lookahead:
        return False
    if lookahead.get("budget_exhausted"):
        return True
    if lookahead.get("any_pass") or lookahead.get("valid_eos"):
        return False
    return any(draft.get("geometry") == "budget" for draft in lookahead.get("drafts", []))


def label_move(
    verdict: dict[str, Any] | None,
    lookahead: dict[str, Any] | None,
    *,
    depth: int,
    depth_limit: int,
    is_eos: bool,
    cfg: RewardConfig,
) -> tuple[str, float]:
    """Assign one discrete OPSD label and scalar reward r to a tried move or EOS."""
    if is_eos:
        label = "fail" if depth < cfg.min_eos_parts else "untried"
        return label, cfg.reward_for(label)

    if verdict is None:
        return "untried", cfg.reward_for("untried")

    geom = verdict.get("geometry", "NOT_RUN")
    if geom == "missing_geometry":
        return "unverifiable", cfg.reward_for("unverifiable")
    if geom != "PASS":
        return "fail", cfg.reward_for("fail")

    load = verdict.get("load")
    if not load:
        # Geometry-only or un-evaluated physics
        return "uncertain", cfg.reward_for("uncertain")

    cat = load.get("opsd_category")
    if cat is None:
        status = load.get("status")
        if status == "PASS":
            cat = "pass"
        elif status == "UNKNOWN":
            cat = "unverifiable" if "mass" in str(load.get("reason", "")) or "com" in str(load.get("reason", "")) else "uncertain"
        else:
            cat = "fail"

    if cat == "unverifiable":
        return "unverifiable", cfg.reward_for("unverifiable")
    if cat == "uncertain":
        return "uncertain", cfg.reward_for("uncertain")
    if cat != "pass":
        return "fail", cfg.reward_for("fail")

    # Passed geometry + physics!
    if depth + 1 >= depth_limit:
        return "safe", cfg.reward_for("safe")

    if lookahead is None or lookahead_interrupted(lookahead):
        return "uncertain", cfg.reward_for("uncertain")

    passes_lookahead = bool(lookahead.get("any_pass")) or (
        cfg.eos_satisfies_lookahead and bool(lookahead.get("valid_eos"))
    )
    label = "safe" if passes_lookahead else "dead_end"
    return label, cfg.reward_for(label)

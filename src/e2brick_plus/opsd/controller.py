"""PhysBrick-OPSD inference & on-policy rollout collection controller (Pages 2, 5, 8-9)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any, Callable

import bricknet

from ..semantic import local_model
from .catalogue import CatalogueRescue
from .config import FRAMES, InferenceConfig, RewardConfig
from .geometry import AssemblyState, DEFAULT_RESOURCES, realize_reseated
from .physics import load_opsd_profile, opsd_check
from .prompts import build_prompt_ids, encode_action_ids
from .rewards import label_move


def seed_for(namespace: str, text: str) -> int:
    digest = hashlib.sha256(f"{namespace}\n{text}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


@dataclass
class OPSDLedger:
    """Single accounting ledger for every draw, placement, geometry call, check, veto, and backtrack."""

    deadline: float
    cfg: InferenceConfig
    placements: int = 0
    checks: int = 0
    draws: int = 0
    model_calls: int = 0
    geometry_calls: int = 0
    vetoes: int = 0
    backtracks: int = 0
    rescue_commits: int = 0
    decoder_seconds: float = 0.0
    check_seconds: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    step_rows: list[dict[str, Any]] = field(default_factory=list)

    def draw_limit_remaining(self) -> int:
        return max(0, self.cfg.draw_limit - self.draws)

    def available(self) -> bool:
        return (
            self.placements < self.cfg.placement_limit
            and self.checks < self.cfg.check_limit
            and self.geometry_calls < self.cfg.geometry_limit
            and monotonic() < self.deadline
        )


def recount_opsd(record: dict[str, Any], cfg: InferenceConfig | None = None) -> None:
    """Verify that reported draws, placements, geometry_calls, checks, vetoes, and backtracks match the trace."""
    draws = sum(ev.get("draws", 0) for ev in record["trace"])
    placements = sum(ev.get("placements", 0) for ev in record["trace"])
    geometry_calls = sum(ev.get("geometry_calls", 0) for ev in record["trace"])
    checks = sum(ev.get("checks", 0) for ev in record["trace"])
    vetoes = sum(ev.get("vetoes", 0) for ev in record["trace"])
    backtracks = sum(ev.get("kind") == "backtrack" for ev in record["trace"])
    assert (draws, placements, geometry_calls, checks, vetoes, backtracks) == (
        record["draws"],
        record["placements"],
        record["geometry_calls"],
        record["checks"],
        record["vetoes"],
        record["backtracks"],
    ), "Trace accounting mismatch"
    if cfg is not None:
        assert record["depth"] <= cfg.depth_limit
        assert placements <= cfg.placement_limit
        assert checks <= cfg.check_limit
        assert draws <= cfg.draw_limit
        assert geometry_calls <= cfg.geometry_limit


def make_model_proposer(model, tokenizer, *, compute_logps: bool = True) -> Callable:
    """Wrap a causal LM + tokenizer into the OPSD proposer interface."""
    from .models import sample_proposals_with_logps

    def propose(caption: str, frame: str | None, prefix: str, seed: int, width: int, depth: int) -> list[dict[str, Any]]:
        return sample_proposals_with_logps(
            model,
            tokenizer,
            caption,
            frame,
            prefix,
            seed,
            width=width,
            depth=depth,
            compute_logps=compute_logps,
        )

    return propose


def _gate_candidate(
    state: AssemblyState,
    action: str,
    frame: str,
    ledger: OPSDLedger,
    profile: dict[str, Any] | None,
    resources: Path,
    event_counters: dict[str, int],
) -> tuple[AssemblyState | None, dict[str, Any]]:
    """Run Geometry -> Re-seat -> CoG support -> Connector capacity on one candidate move."""
    ledger.placements += 1
    ledger.geometry_calls += 1
    event_counters["placements"] += 1
    event_counters["geometry_calls"] += 1

    nxt, geom_reason = realize_reseated(state, action, frame, resources)
    verdict: dict[str, Any] = {"action": action, "geometry": geom_reason, "accepted": False}
    if nxt is None:
        return None, verdict

    if ledger.cfg.mechanics:
        ledger.checks += 1
        event_counters["checks"] += 1
        t0 = monotonic()
        load = opsd_check(nxt.graph, profile=profile, resources=resources)
        dt = monotonic() - t0
        ledger.check_seconds += dt
        verdict["load"] = {
            k: load[k]
            for k in (
                "status",
                "reason",
                "opsd_category",
                "opsd_reason",
                "input_sha256",
                "connection_loads",
                "solver_status",
                "holding_torque_joints",
                "freed_axis_counterfactual",
            )
            if k in load
        }
        phys = load.get("physics", {})
        if "minimum_capacity_multiplier" in phys:
            verdict["load"]["minimum_capacity_multiplier"] = phys["minimum_capacity_multiplier"]
        verdict["load"]["check_seconds"] = dt
        if load["status"] != "PASS":
            return None, verdict

    verdict["accepted"] = True
    return nxt, verdict


def _run_lookahead(
    proposer: Callable,
    caption: str,
    nxt_state: AssemblyState,
    seed: int,
    ledger: OPSDLedger,
    profile: dict[str, Any] | None,
    resources: Path,
    event_counters: dict[str, int],
) -> dict[str, Any]:
    """Draft follow-up moves from nxt_state and gate each to detect dead ends."""
    if nxt_state.depth >= ledger.cfg.depth_limit:
        return {"skipped_at_depth_limit": True, "any_pass": True, "valid_eos": False, "drafts": []}

    limit = min(ledger.cfg.lookahead_drafts, ledger.draw_limit_remaining())
    if limit <= 0 or not ledger.available():
        # Budget exhausted during lookahead: do not falsely mark as dead end; mark undetermined.
        return {"budget_exhausted": True, "any_pass": True, "valid_eos": False, "drafts": []}

    t0 = monotonic()
    drafts = proposer(
        caption,
        nxt_state.frame,
        nxt_state.text,
        seed_for(f"{seed}/lookahead/{nxt_state.frame}/{nxt_state.depth}", caption + "\n" + nxt_state.text),
        limit,
        nxt_state.depth,
    )
    ledger.decoder_seconds += monotonic() - t0
    ledger.model_calls += 1
    ledger.draws += len(drafts)
    event_counters["draws"] += len(drafts)

    valid_eos = bool(drafts and drafts[0].get("eos") and nxt_state.depth >= ledger.cfg.min_eos_parts)
    results: list[dict[str, Any]] = []
    any_pass = False
    for rank, d in enumerate(drafts, 1):
        entry: dict[str, Any] = {
            "rank": rank,
            "text": d.get("text", ""),
            "eos": bool(d.get("eos")),
            "complete": bool(d.get("complete")),
            "token_ids": d.get("token_ids"),
            "ref_token_logps": d.get("ref_token_logps"),
        }
        if d.get("eos"):
            entry["accepted"] = nxt_state.depth >= ledger.cfg.min_eos_parts
            results.append(entry)
            continue
        if not d.get("complete"):
            entry["geometry"] = "incomplete_proposal"
            entry["accepted"] = False
            results.append(entry)
            continue
        if not ledger.available():
            entry["geometry"] = "budget"
            entry["accepted"] = False
            results.append(entry)
            break
        child, verdict = _gate_candidate(
            nxt_state, d["text"], nxt_state.frame, ledger, profile, resources, event_counters
        )
        entry.update(verdict)
        results.append(entry)
        if child is not None:
            any_pass = True
            if not ledger.cfg.collect_data:
                break

    return {
        "any_pass": any_pass,
        "valid_eos": valid_eos,
        "drafts": results,
    }


def generate_opsd(
    caption: str,
    proposer: Callable,
    *,
    tokenizer=None,
    cfg: InferenceConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    profile: dict[str, Any] | None = None,
    resources: Path = DEFAULT_RESOURCES,
    rescue_helper: CatalogueRescue | None = None,
    seed: int = 0,
    family: str = "",
    stratum: str = "",
    model_name: str = "",
    round_idx: int = 0,
) -> tuple[AssemblyState, dict[str, Any], list[dict[str, Any]]]:
    """Run the complete 8-step PhysBrick-OPSD inference & data-collection controller.

    Returns `(final_state, run_record, step_rows)`.
    """
    cfg = InferenceConfig() if cfg is None else cfg
    reward_cfg = RewardConfig() if reward_cfg is None else reward_cfg
    profile = load_opsd_profile() if (cfg.mechanics and profile is None) else profile
    if cfg.use_catalogue_rescue and rescue_helper is None:
        rescue_helper = CatalogueRescue(resources=resources)

    start_time = monotonic()
    ledger = OPSDLedger(deadline=start_time + cfg.seconds, cfg=cfg)
    state = AssemblyState()

    # Stack of backtrackable commit frames: each entry holds remaining untested candidates at that parent
    # frame = {"parent": AssemblyState, "committed_action": str, "excluded": set[str], "pending": list[...]}
    backtrack_stack: list[dict[str, Any]] = []
    excluded_at_prefix: dict[str, set[str]] = {}
    stop_reason = "budget"

    def _sample(cur_state: AssemblyState, width: int, ev: dict[str, int], tag: str = "main") -> list[dict[str, Any]]:
        w = min(width, ledger.draw_limit_remaining())
        if w <= 0:
            return []
        t0 = monotonic()
        batch = proposer(
            caption,
            cur_state.frame,
            cur_state.text,
            seed_for(f"{seed}/{tag}/{cur_state.frame}/{cur_state.depth}", caption + "\n" + cur_state.text),
            w,
            cur_state.depth,
        )
        ledger.decoder_seconds += monotonic() - t0
        ledger.model_calls += 1
        ledger.draws += len(batch)
        ev["draws"] += len(batch)
        return batch

    def _record_step_row(
        cur_state: AssemblyState,
        tried_entries: list[dict[str, Any]],
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        if not cfg.collect_data:
            return
        prompt_ids = (
            build_prompt_ids(tokenizer, caption, cur_state.frame, cur_state.text)
            if tokenizer is not None
            else None
        )
        row = {
            "caption": caption,
            "family": family,
            "stratum": stratum,
            "frame": cur_state.frame,
            "depth": cur_state.depth,
            "prefix": cur_state.text,
            "prompt_ids": prompt_ids,
            "tried_moves": tried_entries,
            "model": model_name,
            "round": round_idx,
            "seed": seed,
            **(extra_meta or {}),
        }
        ledger.step_rows.append(row)

    while state.depth < cfg.depth_limit and ledger.available():
        ev_counters = {"draws": 0, "placements": 0, "geometry_calls": 0, "checks": 0, "vetoes": 0}
        event: dict[str, Any] = {
            "kind": "root" if state.depth == 0 else "step",
            "depth": state.depth,
            "frame": state.frame,
            "prefix": state.text,
            "attempts": [],
            "committed": False,
        }
        ledger.events.append(event)

        if state.depth == 0:
            batch = _sample(state, cfg.root_width, ev_counters, tag="root")
            if not batch:
                stop_reason = "budget"
                event.update(ev_counters)
                break

            seen_roots: set[str] = set()
            tried_root_rows: list[dict[str, Any]] = []
            passing_roots: list[tuple[str, str, AssemblyState, dict[str, Any], dict[str, Any] | None]] = []
            excluded_roots = excluded_at_prefix.get("", set())

            for idx, item in enumerate(batch, 1):
                if item.get("eos") or not item.get("complete"):
                    if item.get("eos") and tokenizer is not None and item.get("ref_token_logps") is not None:
                        tried_root_rows.append({
                            "rank": idx,
                            "action": "",
                            "is_eos": True,
                            "token_ids": item.get("token_ids") or encode_action_ids(tokenizer, "", is_eos=True),
                            "ref_token_logps": item.get("ref_token_logps"),
                            "verdict": {"geometry": "eos_at_root", "accepted": False},
                            "lookahead": None,
                            "label": "fail",
                            "reward": reward_cfg.reward_for("fail"),
                        })
                    continue
                action = item["text"]
                if action in seen_roots:
                    continue
                seen_roots.add(action)

                best_label = "fail"
                best_reward = reward_cfg.reward_for("fail")
                best_verdict: dict[str, Any] | None = None
                best_la: dict[str, Any] | None = None
                frame_trials = []

                for frame in FRAMES:
                    if not ledger.available():
                        break
                    if (action, frame) in excluded_roots:
                        continue
                    nxt, verdict = _gate_candidate(state, action, frame, ledger, profile, resources, ev_counters)
                    la = None
                    if nxt is not None and cfg.use_dead_end_veto:
                        la = _run_lookahead(proposer, caption, nxt, seed, ledger, profile, resources, ev_counters)
                    lbl, rew = label_move(
                        verdict,
                        la,
                        depth=0,
                        depth_limit=cfg.depth_limit,
                        is_eos=False,
                        cfg=reward_cfg,
                    )
                    frame_trials.append({"frame": frame, "verdict": verdict, "lookahead": la, "label": lbl, "reward": rew})
                    if best_verdict is None or rew > best_reward:
                        best_label, best_reward, best_verdict, best_la = lbl, rew, verdict, la

                    passes_veto = (nxt is not None) and (
                        not cfg.use_dead_end_veto or la is None or la["any_pass"] or (cfg.eos_satisfies_lookahead and la.get("valid_eos"))
                    )
                    if nxt is not None and not passes_veto:
                        ledger.vetoes += 1
                        ev_counters["vetoes"] += 1
                    if passes_veto:
                        passing_roots.append((action, frame, nxt, verdict, la))
                        break

                event["attempts"].append({"rank": idx, "action": action, "frames": frame_trials})
                tok_ids = item.get("token_ids") or (encode_action_ids(tokenizer, action) if tokenizer is not None else None)
                tried_root_rows.append({
                    "rank": idx,
                    "action": action,
                    "is_eos": False,
                    "token_ids": tok_ids,
                    "ref_token_logps": item.get("ref_token_logps"),
                    "verdict": best_verdict,
                    "lookahead": best_la,
                    "label": best_label,
                    "reward": best_reward,
                })
                if passing_roots and not cfg.collect_data:
                    break

            _record_step_row(state, tried_root_rows)
            event.update(ev_counters)
            if not passing_roots:
                stop_reason = "candidate_pool_exhausted" if ledger.available() else "budget"
                break

            chosen_action, chosen_frame, chosen_state, _, _ = passing_roots[0]
            event["committed"] = True
            event["chosen_action"] = chosen_action
            event["chosen_frame"] = chosen_frame
            # Only push backtrack at root if we didn't test everything yet or have alternatives
            if cfg.max_backtracks > 0:
                backtrack_stack.append({
                    "parent": state,
                    "committed_key": (chosen_action, chosen_frame),
                })
            state = chosen_state
            continue

        # depth >= 1
        batch = _sample(state, cfg.step_width, ev_counters, tag="step")
        if not batch:
            stop_reason = "budget"
            event.update(ev_counters)
            break

        top_is_eos = bool(batch[0].get("eos"))
        if top_is_eos and state.depth >= cfg.min_eos_parts:
            event.update(ev_counters)
            event["stop"] = "eos"
            stop_reason = "eos"
            break

        excluded = excluded_at_prefix.get(state.text, set())
        seen_actions: set[str] = set()
        tried_step_rows: list[dict[str, Any]] = []
        passing_candidates: list[tuple[str, AssemblyState, str]] = []
        declarations: list[str] = []
        seen_decls: set[str] = set()

        for idx, item in enumerate(batch, 1):
            is_eos = bool(item.get("eos"))
            action = "" if is_eos else item.get("text", "")
            if not is_eos and "\n" in action:
                decl = action.splitlines()[0] + "\n"
                if decl not in seen_decls:
                    seen_decls.add(decl)
                    declarations.append(decl)

            if is_eos:
                lbl, rew = label_move(None, None, depth=state.depth, depth_limit=cfg.depth_limit, is_eos=True, cfg=reward_cfg)
                ev_att = {"rank": idx, "is_eos": True, "label": lbl, "reward": rew, "accepted": False}
                event["attempts"].append(ev_att)
                tok_ids = item.get("token_ids") or (encode_action_ids(tokenizer, "", is_eos=True) if tokenizer is not None else None)
                tried_step_rows.append({
                    "rank": idx,
                    "action": "",
                    "is_eos": True,
                    "token_ids": tok_ids,
                    "ref_token_logps": item.get("ref_token_logps"),
                    "verdict": {"geometry": "eos_before_min_parts", "accepted": False},
                    "lookahead": None,
                    "label": lbl,
                    "reward": rew,
                })
                continue

            if not item.get("complete"):
                event["attempts"].append({"rank": idx, "action": action, "geometry": "incomplete_proposal", "accepted": False})
                continue
            if action in seen_actions:
                continue
            seen_actions.add(action)
            if action in excluded:
                event["attempts"].append({"rank": idx, "action": action, "geometry": "excluded_by_backtrack", "accepted": False})
                continue
            if not ledger.available():
                break

            nxt, verdict = _gate_candidate(state, action, state.frame, ledger, profile, resources, ev_counters)
            la = None
            if nxt is not None and cfg.use_dead_end_veto:
                la = _run_lookahead(proposer, caption, nxt, seed, ledger, profile, resources, ev_counters)
            lbl, rew = label_move(
                verdict, la, depth=state.depth, depth_limit=cfg.depth_limit, is_eos=False, cfg=reward_cfg
            )
            passes_veto = (nxt is not None) and (
                not cfg.use_dead_end_veto or la is None or la["any_pass"] or (cfg.eos_satisfies_lookahead and la.get("valid_eos"))
            )
            if nxt is not None and not passes_veto:
                ledger.vetoes += 1
                ev_counters["vetoes"] += 1

            event["attempts"].append({
                "rank": idx,
                "source": "native",
                **verdict,
                "lookahead": la,
                "label": lbl,
                "reward": rew,
                "vetoed": bool(nxt is not None and not passes_veto),
            })
            tok_ids = item.get("token_ids") or (encode_action_ids(tokenizer, action) if tokenizer is not None else None)
            tried_step_rows.append({
                "rank": idx,
                "action": action,
                "is_eos": False,
                "token_ids": tok_ids,
                "ref_token_logps": item.get("ref_token_logps"),
                "verdict": verdict,
                "lookahead": la,
                "label": lbl,
                "reward": rew,
            })
            if passes_veto:
                passing_candidates.append((action, nxt, "native"))
                if not cfg.collect_data:
                    break

        _record_step_row(state, tried_step_rows)

        # Step 5: Catalogue rescue if every sampled candidate failed or was vetoed
        if not passing_candidates and cfg.use_catalogue_rescue and rescue_helper is not None and ledger.available():
            exclude_rescue = seen_actions | excluded
            for decl in declarations:
                if not ledger.available() or passing_candidates:
                    break
                for action in islice(rescue_helper.candidate_actions(state, decl, exclude=exclude_rescue), cfg.rescue_screen_cap):
                    if not ledger.available():
                        break
                    exclude_rescue.add(action)
                    nxt, verdict = _gate_candidate(state, action, state.frame, ledger, profile, resources, ev_counters)
                    la = None
                    if nxt is not None and cfg.use_dead_end_veto:
                        la = _run_lookahead(proposer, caption, nxt, seed, ledger, profile, resources, ev_counters)
                    passes_veto = (nxt is not None) and (
                        not cfg.use_dead_end_veto or la is None or la["any_pass"] or (cfg.eos_satisfies_lookahead and la.get("valid_eos"))
                    )
                    if nxt is not None and not passes_veto:
                        ledger.vetoes += 1
                        ev_counters["vetoes"] += 1
                    event["attempts"].append({
                        "source": "catalogue_rescue",
                        **verdict,
                        "lookahead": la,
                        "vetoed": bool(nxt is not None and not passes_veto),
                    })
                    if passes_veto:
                        passing_candidates.append((action, nxt, "catalogue_rescue"))
                        ledger.rescue_commits += 1
                        break

        event.update(ev_counters)
        if passing_candidates:
            chosen_action, chosen_state, src = passing_candidates[0]
            event["committed"] = True
            event["chosen_action"] = chosen_action
            event["chosen_source"] = src
            if cfg.max_backtracks > 0:
                backtrack_stack.append({
                    "parent": state,
                    "committed_key": chosen_action,
                })
            state = chosen_state
            continue

        # Step 6: Bounded backtrack if rescue also failed
        if ledger.backtracks < cfg.max_backtracks and backtrack_stack and ledger.available():
            frame_entry = backtrack_stack.pop()
            parent_state = frame_entry["parent"]
            excluded_at_prefix.setdefault(parent_state.text, set()).add(frame_entry["committed_key"])
            ledger.backtracks += 1
            ledger.events.append({
                "kind": "backtrack",
                "from_depth": state.depth,
                "to_depth": parent_state.depth,
                "excluded": str(frame_entry["committed_key"]),
                "draws": 0,
                "placements": 0,
                "geometry_calls": 0,
                "checks": 0,
                "vetoes": 0,
            })
            state = parent_state
            continue

        stop_reason = "candidate_pool_exhausted" if ledger.available() else "budget"
        break

    if state.depth >= cfg.depth_limit:
        stop_reason = "part_limit"

    elapsed = monotonic() - start_time
    # Attach run metadata to every collected step row
    for srow in ledger.step_rows:
        srow["stop_reason"] = stop_reason
        srow["final_depth"] = state.depth
        srow["run_draws"] = ledger.draws
        srow["run_checks"] = ledger.checks
        srow["run_seconds"] = elapsed

    record: dict[str, Any] = {
        "caption": caption,
        "family": family,
        "stratum": stratum,
        "frame": state.frame,
        "program": state.text,
        "depth": state.depth,
        "stop": stop_reason,
        "seconds": elapsed,
        "rotation": None if state.rotation is None else state.rotation.tolist(),
        "placements": ledger.placements,
        "checks": ledger.checks,
        "draws": ledger.draws,
        "geometry_calls": ledger.geometry_calls,
        "model_calls": ledger.model_calls,
        "vetoes": ledger.vetoes,
        "backtracks": ledger.backtracks,
        "rescue_commits": ledger.rescue_commits,
        "decoder_seconds": ledger.decoder_seconds,
        "check_seconds": ledger.check_seconds,
        "mechanics_online": cfg.mechanics,
        "seed": seed,
        "trace": ledger.events,
    }
    recount_opsd(record, cfg)
    return state, record, ledger.step_rows

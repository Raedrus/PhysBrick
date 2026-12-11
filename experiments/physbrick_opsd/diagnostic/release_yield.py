"""Summarize paired release feasibility and export eligible examples for independent review."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from e2brick_plus.opsd.release_supervision import certified_endpoint, paired_advantages
from experiments.physbrick_opsd.diagnostic.release_native import write_json


def reason(branch):
    if branch["status"] == "prefix_rejected":
        event = branch["extension_prefixes"][-1]
        return event.get("load", {}).get("opsd_reason", event["geometry"])
    if branch["status"] == "release_rejected":
        endpoint = branch["endpoint"]
        if branch["support_issue"]:
            return branch["support_issue"]
        if endpoint["status"] != "PASS":
            return endpoint["reason"]
        for name in ("sat", "pybullet"):
            if endpoint[name]["status"] != "PASS":
                return f"independent_{name}:" + endpoint[name]["reason"]
        return "required_contacts_missing"
    return branch["status"]


def eligible_pairs(state):
    seeds = state["release_supervision"]["continuation_seeds"]
    moves = state["tried_moves"]
    certificates = [{b["seed"]: b for b in m["endpoints"] if certified_endpoint(b)} for m in moves]
    for i, j in combinations(range(len(moves)), 2):
        matches = [s for s in seeds if s in certificates[i] and s in certificates[j] and
                   certificates[i][s]["released_cad_sha256"] != certificates[j][s]["released_cad_sha256"]]
        if matches:
            yield i, j, matches, certificates[i], certificates[j]


def audit_family(row, blind, key):
    case = row["case"]
    tally = Counter(families=1, sampled_states=len(row["states"]), distinct_pairs_on_any_matched_seed=0,
                    distinct_pairs_on_both_matched_seeds=0)
    failure_modes = Counter()
    tally["model_seconds"] = row["model_seconds"]
    tally["wall_seconds"] = row["wall_seconds"]
    for state_counter, state in enumerate(row["states"]):
        moves = state["tried_moves"]
        seeds = state["release_supervision"]["continuation_seeds"]
        by_state = Counter()
        tally["distinct_actions"] += len(moves)
        tally["immediate_admissible_actions"] += sum(move["immediate_admissible"] for move in moves)
        for move in moves:
            if not move["immediate_admissible"]:
                v = move.get("immediate_receipt") or {}
                failure_modes["immediate:" + v.get("load", {}).get("opsd_reason", v.get("geometry", "illegal_eos"))] += 1
            releases = [branch for branch in move["endpoints"] if certified_endpoint(branch)]
            tally["certified_actions"] += bool(releases)
            by_state["certified_actions"] += bool(releases)
            for branch in move["endpoints"]:
                tally["branch_outcomes"] += 1
                tally["model_completed_branches"] += branch["stop_reason"] != "immediate_eos"
                tally["certified_outcomes"] += bool(certified_endpoint(branch))
                tally["token_cuts"] += branch["stop_reason"] == "token_cap"
                tally["time_cuts"] += branch["stop_reason"] == "timeout"
                if not certified_endpoint(branch):
                    failure_modes["branch:" + reason(branch)] += 1
        tally["states_with_two_certified_actions_either_seed"] += by_state["certified_actions"] >= 2
        for i, j, matches, first, second in eligible_pairs(state):
            by_state["paired_any_seed"] += 1
            tally["distinct_pairs_on_any_matched_seed"] += 1
            if matches != seeds:
                continue
            by_state["paired_both_seeds"] += 1
            tally["distinct_pairs_on_both_matched_seeds"] += 1
            pair_identity = f"{case['family']}/{state_counter}/{i}/{j}"
            for seed in seeds:
                blind_id = hashlib.sha256(f"{pair_identity}/{seed}".encode()).hexdigest()[:14]
                order = [first[seed], second[seed]]
                order_tokens = [moves[i]["token_ids"], moves[j]["token_ids"]]
                if random.Random(blind_id).getrandbits(1):
                    order.reverse()
                    order_tokens.reverse()
                blind.append({"review_id": blind_id, "caption": case["caption"],
                              "a_render_id": order[0]["render_id"], "b_render_id": order[1]["render_id"],
                              "preference": None})
                key.append({"review_id": blind_id, "pair_identity": pair_identity, "seed": seed,
                            "a_token_ids": order_tokens[0], "b_token_ids": order_tokens[1],
                            "a_cad": order[0]["released_cad_path"], "b_cad": order[1]["released_cad_path"]})
        tally["states_with_distinct_pair_any_seed"] += bool(by_state["paired_any_seed"])
        tally["states_with_distinct_pair_both_seeds"] += bool(by_state["paired_both_seeds"])
        advantages = paired_advantages(moves, seeds, state["release_supervision"]["preferences"])
        tally["states_with_repeat_visual_preference"] += any(advantages.values())
    tally["families_mechanically_eligible_for_review"] += bool(tally["states_with_distinct_pair_both_seeds"])
    tally["families_with_repeat_visual_preference"] += bool(tally["states_with_repeat_visual_preference"])
    return {"source_id": case["source_id"], "family": case["family"], "category": case["category"],
            "size_band": case["size_band"], "counts": dict(tally), "failure_modes": dict(failure_modes)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    folder = args.folder
    protocol = json.loads((folder / "pair_yield_protocol.json").read_text())
    panel = json.loads((folder.parent / "panel.json").read_text())["train"]
    totals = Counter()
    classes, sizes = defaultdict(Counter), defaultdict(Counter)
    failures = Counter()
    blind, key, rows = [], [], []
    for case in panel:
        path = folder / "pair_yield" / f"{case['family']}.json"
        if not path.exists():
            continue
        row = audit_family(json.loads(path.read_text()), blind, key)
        rows.append(row)
        totals.update(row["counts"])
        classes[row["category"]].update(row["counts"])
        sizes[row["size_band"]].update(row["counts"])
        failures.update(row["failure_modes"])
    n = totals["families"]
    informative = totals["families_with_repeat_visual_preference"]
    eligible = totals["families_mechanically_eligible_for_review"]
    categories = sum(bool(x["families_with_repeat_visual_preference"]) for x in classes.values())
    operational_stop = n >= 2 * protocol["first_tranche_families"] and eligible == 0
    fit_gate = informative >= protocol["minimum_informative_train_families"] and categories >= protocol["minimum_informative_categories"]
    if n == len(panel) or totals["model_seconds"] >= 60 * protocol["maximum_screen_model_minutes"]:
        collection_budget_complete = True
    else:
        collection_budget_complete = False
    summary = {"version": protocol["version"], "counts": dict(totals), "categories": classes, "sizes": sizes,
               "failure_modes": failures, "families": rows, "frozen_train_families": len(panel),
               "mechanical_futility_stop": operational_stop, "collection_budget_complete": collection_budget_complete,
               "adapter_fit_gate_passed": fit_gate,
               "projected_model_minutes_remaining_at_observed_rate": totals["model_seconds"] / 60 * (len(panel) - n) / max(n, 1),
               "model_minutes_per_informative_family": totals["model_seconds"] / 60 / informative if informative else None,
               "reviewer_agreement": None, "independent_reviews": 0}
    write_json(folder / "yield_summary.json", summary)
    if blind:
        random.Random(protocol["discovery_seed"]).shuffle(blind)
        write_json(folder / "blind_release_review.json", {"options": ["A", "B", "tie", "unresolved"], "rows": blind})
        write_json(folder / "blind_release_key.json", key)
    print(json.dumps({"counts": totals, "top_failure_modes": failures.most_common(10), "fit_gate": fit_gate,
                      "operational_stop": operational_stop, "review_items": len(blind)}, indent=2), flush=True)


if __name__ == "__main__":
    main()

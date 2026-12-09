"""Audit archived Stage 2.3b probe failures and compare scores on identical candidates."""

import argparse
from collections import Counter, defaultdict
import gc
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from audit_dpop_gates import native_width_one
from checked_io import save
from stage22_train import example, score_examples
from stage22b_common import load_merged_model
from stage22b_train import adapter_hashes
from stage23_eval import paired
from stage23b_screen import MID, SCREEN
from week2 import fingerprint, jsonl, read, require_reference, tokenizer_only

ARMS = ("base_ref", "dpop_collision_mid", "dpop_mixed_mid", "dpop_eq_mid")
METHODS = ("slate_order", "collision_logp", "collision_plus_mixed_delta", "collision_plus_eq_delta",
           "mixed_delta", "eq_delta")


def field(draw):
    if draw["eos"]:
        return "EOS"
    if not draw["complete"]:
        return "INCOMPLETE"
    receipt = draw["receipt"]
    return receipt["load"]["status"] if receipt["geometry"] == "PASS" else receipt["geometry"]


def original_states():
    path = MID / "probe_states.jsonl"
    states = list(jsonl(path))
    registration = read(MID / "probe_results.json")["registration"]
    assert fingerprint(path) == registration["state_sha256"] and len(states) == 242 and registration["k"] == 8
    assert len({row["family"] for row in states}) == 60
    return states, registration


def load_draws(states, registration):
    draws_by_arm, findings = {}, {}
    for arm in ARMS:
        rows = {}
        counts = defaultdict(Counter)
        coverage = defaultdict(Counter)
        for state in states:
            row = read(MID / "probe" / arm / f"{state['id']}.json")
            assert row["state"] == state and row["adapter"] == registration["adapter_sha256"][arm]
            assert len(row["draws"]) == 8
            unique = {}
            for rank, draw in enumerate(row["draws"], 1):
                label = field(draw)
                counts[state["depth"]][label] += 1
                if draw["complete"]:
                    prior = unique.setdefault(draw["text"], (rank, label))
                    assert prior[1] == label
            rows[state["id"]] = unique
            statuses = {label for _, label in unique.values()}
            group = coverage[state["depth"]]
            group.update({"states": 1, "distinct_complete": len(unique), "any_pass": int("PASS" in statuses),
                          "any_geometry": int(bool({"PASS", "FAIL", "UNKNOWN"} & statuses)),
                          "pass_and_fail": int({"PASS", "FAIL"} <= statuses),
                          "first_draw_pass": int(field(row["draws"][0]) == "PASS")})
        draws_by_arm[arm] = rows
        findings[arm] = dict(raw_draws=counts, state_coverage=coverage)
    return draws_by_arm, findings


def score_pool(pool, registration):
    reference = require_reference()
    assert reference == "bricknet_sft"
    training = read(MID / "training_decision.json")
    assert training["gate"]
    tokenizer = tokenizer_only()
    examples = [example(tokenizer, row["state"], row["action"]) for row in pool]
    for arm in ARMS:
        adapter = None
        if arm != "base_ref":
            adapter = MID / arm / "step_150/adapter"
            hashes = adapter_hashes(adapter)
            assert hashes == training["arms"][arm]["checkpoint"]
            assert hashes["adapter_model.safetensors"] == registration["adapter_sha256"][arm]
        model, _ = load_merged_model(reference, adapter)
        scores = score_examples(model, examples, tokenizer.eos_token_id).tolist()
        for row, ex, score in zip(pool, examples, scores, strict=True):
            row.setdefault("logp", {})[arm] = score
            row["target_tokens"] = len(ex.target)
        print(arm, "scored exact actions", len(pool), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def choices(rows):
    ranked = {method: [] for method in METHODS}
    for row in rows:
        s = row["logp"]
        length = row["target_tokens"]
        c = s["dpop_collision_mid"] / length
        mixed = (s["dpop_mixed_mid"] - s["base_ref"]) / length
        eq = (s["dpop_eq_mid"] - s["base_ref"]) / length
        vals = (-row["rank"], c, c + mixed, c + eq, mixed, eq)
        for method, value in zip(METHODS, vals, strict=True):
            ranked[method].append((value, -row["rank"], row["label"]))
    return ranked


def paired_delta(left, right):
    values = np.array([mean(left[key]) - mean(right[key]) for key in sorted(left.keys() & right.keys())])
    boot = np.random.default_rng(1208).choice(values, size=(10000, len(values))).mean(axis=1)
    return dict(mean=float(values.mean()), interval=np.quantile(boot, [.025, .975]).tolist(), families=len(values))


def summaries(states, pool):
    by_id = defaultdict(list)
    for row in pool:
        by_id[row["state"]["id"]].append(row)
    output = {}
    for depth in range(3):
        picked = {method: defaultdict(list) for method in METHODS}
        pairwise = {method: defaultdict(list) for method in METHODS if method != "slate_order"}
        eligible = [state for state in states if state["depth"] == depth]
        opportunities, both_labelled, geometry = 0, 0, 0
        for state in eligible:
            rows = by_id[state["id"]]
            have = {row["label"] for row in rows}
            opportunities += "PASS" in have
            both_labelled += {"PASS", "FAIL"} <= have
            geometry += bool(rows)
            for method, ordered in choices(rows).items():
                picked[method][state["family"]].append(int(bool(ordered) and max(ordered)[2] == "PASS"))
                if method != "slate_order" and {"PASS", "FAIL"} <= have:
                    yes = [value for value, _, label in ordered if label == "PASS"]
                    no = [value for value, _, label in ordered if label == "FAIL"]
                    pairwise[method][state["family"]].append(mean((p > n) + .5 * (p == n) for p in yes for n in no))
        output[depth] = dict(states=len(eligible), states_with_geometry=geometry, states_with_pass=opportunities,
                             states_with_pass_and_fail=both_labelled, methods={method: dict(
                                 successful_states=sum(map(sum, values.values())), top1_family_mean=mean(map(mean, values.values())),
                                 top1_vs_slate_order=paired_delta(values, picked["slate_order"]),
                                 top1_vs_collision_logp=paired_delta(values, picked["collision_logp"]),
                                 pass_fail_accuracy=mean(map(mean, pairwise[method].values())) if pairwise.get(method) else None,
                             ) for method, values in picked.items()})
    return output


def free_running():
    arms = {arm: {} for arm in ARMS}
    for stage in (SCREEN, MID):
        root = stage / "stage_1b/native_w1"
        for vis in read(root / "visual/endpoints.json"):
            arm = vis["arm"]
            if arm not in arms:
                continue
            path = Path(vis["endpoint"])
            assert path.is_relative_to(root.resolve()) and fingerprint(path) == vis["endpoint_sha256"]
            row = read(path)
            key = vis["family"], vis["seed"]
            assert key == (row["family"], row["seed"]) and key not in arms[arm]
            attempts = native_width_one(row)
            first_attachment = [verdict for prefix, (verdict, _) in attempts.items() if prefix.count("\n") == 1]
            assert len(first_attachment) == int(row["depth"] > 0)
            arms[arm][key] = dict(root_pass=(int(row["depth"] > 0), 1),
                                  reached_root_attachment_pass=(first_attachment.count("PASS"), len(first_attachment)),
                                  second_piece=(int(row["depth"] >= 2), 1), checked_vqa=(vis["checked_vqa"], 1))
    assert all(len(group) == 120 for group in arms.values())
    totals = {arm: {metric: [sum(row[metric][index] for row in group.values()) for index in (0, 1)]
                    for metric in next(iter(group.values()))} for arm, group in arms.items()}
    return dict(arms=totals, paired={arm: paired(arms[arm], arms["dpop_collision_mid"]) for arm in ARMS[2:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    states, registration = original_states()
    draws, failure_audit = load_draws(states, registration)
    pool = [dict(state=state, action=action, rank=rank, label=label) for state in states
            for action, (rank, label) in draws["dpop_collision_mid"][state["id"]].items()
            if label in ("PASS", "FAIL", "UNKNOWN")]
    score_path = args.out / "fixed_pool_scores.json"
    if score_path.is_file():
        saved = read(score_path)
        assert saved["registration"] == registration
        assert [{k: row[k] for k in ("state", "action", "rank", "label")} for row in saved["rows"]] == pool
        pool = saved["rows"]
    else:
        score_pool(pool, registration)
        save(score_path, dict(registration=registration, proposer="dpop_collision_mid", rows=pool))
    save(args.out / "audit.json", dict(registration=registration, failure_audit=failure_audit, free_running=free_running(),
                                       fixed_pool=dict(actions=len(pool), by_depth=summaries(states, pool))))


if __name__ == "__main__":
    main()

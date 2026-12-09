"""Shared DPOP loss, anchor sampling, and merged inference helpers."""

import random
from time import monotonic

from peft import PeftModel
import torch
import torch.nn.functional as F

from stage22_train import Balanced, SEED
from week2 import OUT as WEEK2, load_model

OUT = WEEK2.parent / "physbrick_dpop_run_20261208"
TRAIN = OUT / "stage22b_train"
CAL = OUT / "stage22c_cal"
EVAL = OUT / "stage22d_eval"


def load_merged_model(reference, adapter=None):
    model, tokenizer = load_model(reference)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
    return model.eval(), tokenizer


def dpop_loss(pos, neg, ref_pos, ref_neg, sizes, *, beta=.2, lambda_dpop=5., lambda_nll=.1):
    margin = (pos - ref_pos) - (neg - ref_neg)
    penalty = lambda_dpop * torch.clamp(ref_pos - pos, min=0.)
    dpop = -F.logsigmoid(beta * (margin - penalty))
    return dpop.mean() + lambda_nll * (-pos / sizes).mean()


def anchor_sampler(anchors):
    return Balanced((family, example) for family, kind, example in anchors if kind == "gt_step")


def sample_anchors(sampler, update):
    return sampler.draw(4, random.Random(SEED + update))


def unique_complete_per_4(record):
    counts = [len({draw["text"] for draw in menu["draws"] if draw["complete"]})
              for menu in record["menus"] if menu["mode"] == "proposal_batch" and len(menu["draws"]) == 4]
    return sum(counts) / len(counts) if counts else None


def is_pool_exhausted(record):
    return float(record["stop"] == "candidate_pool_exhausted")


def is_early_eos_le4(record):
    return float(record["stop"] == "eos" and record["depth"] <= 4)


def checked_adapter(arm, step):
    from week2 import fingerprint, read

    label = f"step_{step:03d}"
    folder = TRAIN / arm / label / "adapter"
    files = read(TRAIN / "decision.json")["arms"][arm]["checkpoints"][label]
    assert all(fingerprint(folder / name) == value for name, value in files.items()), folder
    return folder, files["adapter_model.safetensors"]


def generate_interleaved(root, reference, policies, mode, width):
    from controller import generate
    from generate import policy_for
    from joint_coverage import JointMenus
    from week2 import LIMITS, PROFILES, TABLE, certify, endpoint_path, load_endpoint, read, recount

    cases = read(root / "dev_cohort.json")["cases"]
    deck = list(policies)
    table = read(TABLE)
    pair_menu = JointMenus(read(PROFILES)).get
    models = {}
    started = monotonic()
    for index, case in enumerate(cases):
        for seed in (0, 1):
            offset = (index * 2 + seed) % len(deck)
            for arm in deck[offset:] + deck[:offset]:
                path = endpoint_path(root, arm, case, seed)
                adapter, weight_hash = policies[arm]
                if path.exists():
                    result = load_endpoint(path, case, seed)
                    assert (result["arm"], result["queue_limit"], result["adapter"]) == (arm, width, weight_hash)
                    continue
                if arm not in models:
                    models[arm] = load_merged_model(reference, adapter)
                model, tokenizer = models[arm]
                native_first = mode != "native"
                draft, menu, pending = policy_for(model, tokenizer, mode, table, {}, seed,
                                                  pair_menu=pair_menu, native_first=native_first)
                state, result = generate(case["caption"], draft, policy=menu, seed=seed, mechanics=True,
                                         root_select=native_first, pending_requirement=pending,
                                         queue_limit=width, record_draws=True, full_slates=True, **LIMITS)
                result.update(caption=case["caption"], family=case["family"], seed=seed, arm=arm, queue_limit=width,
                              adapter=weight_hash, root_select=native_first, mechanics_online=True)
                recount(result)
                certify(path, state, result, True)
                print(root.name, arm, case["id"], seed, result["depth"], result["stop"],
                      round(result["seconds"], 3), flush=True)
    print(root.name, "generation elapsed seconds", round(monotonic() - started, 1), flush=True)


def score_regime(root, policies):
    from pathlib import Path

    from stage12_run import evaluate
    from stage23_eval import first_proposals
    from week2 import LIMITS, endpoint_path, fingerprint, load_endpoint, read

    evaluate(root, policies)
    cases = {case["family"]: case for case in read(root / "dev_cohort.json")["cases"]}
    groups = {arm: {} for arm in policies}
    for vis in read(root / "visual/endpoints.json"):
        arm, family, seed = vis["arm"], vis["family"], vis["seed"]
        case = cases[family]
        key = family, seed
        path = endpoint_path(root, arm, case, seed)
        assert Path(vis["endpoint"]) == path.resolve() and fingerprint(path) == vis["endpoint_sha256"]
        assert key not in groups[arm] and seed in (0, 1)
        result = load_endpoint(path, case, seed)
        assert result["adapter"] == policies[arm][1] and result["arm"] == arm
        audit = result["offline_audit"]["status"]
        assert (audit == "PASS") == vis["nominal"]
        checked = sum(row.get("load", {}).get("status") == "PASS" for row in result["replay"])
        base = {k: (result[k], 1) for k in ("placements", "checks", "draws", "model_calls", "decoder_seconds",
                                            "geometry_calls", "seconds")}
        base.update(second_piece=(float(checked >= 2), 1), checked_parts=(checked, 1),
                    all_prefix_pass=(float(vis["nominal"]), 1), checked_vqa=(vis["checked_vqa"], 1),
                    eos_rate=(float(vis["nominal"] and result["stop"] == "eos"), 1),
                    offline_replay_failure=(float(audit in ("FAIL", "UNKNOWN")), 1),
                    wall_time_overrun=(float(result["seconds"] > LIMITS["seconds"]), 1),
                    pool_exhausted=(is_pool_exhausted(result), 1), early_eos_le4=(is_early_eos_le4(result), 1))
        base.update({k: (vis[k] or 0., 1) for k in ("vqa", "siglip", "dino")})
        base.update({f"{k}_per_part": (result[k], checked) for k in ("placements", "checks", "draws")})
        first = first_proposals(result)
        base.update(first_proposal_geom_pass=(first["geometry"], first["attempts"]),
                    first_proposal_eq_pass=(first["equilibrium"], first["geometry"]),
                    first_proposal_overall_pass=(first["equilibrium"], first["attempts"]))
        diversity = unique_complete_per_4(result)
        base["mean_unique_complete_per_4"] = (diversity, 1) if diversity is not None else (0., 0)
        groups[arm][key] = base
    assert all(set(rows) == {(family, seed) for family in cases for seed in (0, 1)} for rows in groups.values())
    return groups


def arm_summaries(groups):
    from stage23_eval import summarize

    arms = {arm: summarize(rows) for arm, rows in groups.items()}
    for metrics in arms.values():
        for name in ("pool_exhausted", "early_eos_le4"):
            count = int(metrics[name]["numerator"])
            metrics[name + "_count"] = dict(mean=count, numerator=count, denominator=1)
    return arms

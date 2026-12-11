"""Collect matched native Stock-4B sibling branches from verified from-empty prefixes."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import monotonic

import bricknet
import numpy as np
from transformers import StoppingCriteria

from e2brick_plus.dataset import sha256
from e2brick_plus.opsd.config import InferenceConfig, RewardConfig
from e2brick_plus.opsd.controller import OPSDLedger, seed_for
from e2brick_plus.opsd.geometry import AssemblyState
from e2brick_plus.opsd.models import load_base_model, sample_proposals_with_logps
from e2brick_plus.opsd.physics import load_opsd_profile
from e2brick_plus.opsd.prompts import frame_rotation, stable_boundary
from e2brick_plus.opsd.release_supervision import RELEASE_SCHEMA_V1, format_release_caption, release_prompt_ids
from e2brick_plus.opsd.rewards import label_move
from experiments.assembly_experience.procedure_model import steps
from experiments.physbrick_opsd.diagnostic.release_native import native_draw, write_json
from experiments.physbrick_opsd.diagnostic.release_replay import intended_vehicle_pose
from experiments.physbrick_opsd.diagnostic.search import costs, try_action
from experiments.physbrick_opsd.diagnostic.support_release import (
    contacted_support_parts, matches_design, profile_fingerprint, record_endpoint, released_graph,
)


def survey_protocol(folder, native, panel_path):
    profile = folder / "checker_profile_128.json"
    validation = json.loads((folder / "checker_profile_128_validation.json").read_text())
    assert profile_fingerprint(load_opsd_profile(profile)) == validation["profile_sha256"]
    files = [profile, panel_path, Path(__file__), Path(__file__).with_name("release_native.py"),
             Path("src/e2brick_plus/opsd/release_supervision.py"),
             Path("src/e2brick_plus/opsd/models.py"), Path("src/e2brick_plus/opsd/trainer.py")]
    return {
        "version": 2, "stage": "native_pair_yield_screen", "input_hashes": {str(p): sha256(p) for p in files},
        "checkpoint": native["checkpoint"], "profile": str(profile), "profile_sha256": validation["profile_sha256"],
        "rotation_hypotheses": [["identity", "identity"], ["x180", "identity"]],
        "state_sampling": "Both roots, plus verified early and deepest distinct from-empty prefixes of the longest route.",
        "decode_stop_rule": "Replay at each complete native action. Stop after the first rejected prefix or exhausted replay budget. Preserve the token stream up to the stop.",
        "continuation_seeds": [31, 73], "discovery_seed": 20261211,
        "proposal_draws_per_state": 6, "distinct_actions_per_state": 4,
        "decode_max_seconds": {"small": 20, "medium": 45, "detailed": 120},
        "decode_max_tokens": {"small": 512, "medium": 1536, "detailed": 4096},
        "checks_per_rollout": 130, "check_wall_seconds_per_rollout": 100,
        "minimum_eos_parts": 3, "temperature": 1.0, "top_k": 20, "top_p": .95,
        "first_tranche_families": 8, "maximum_screen_model_minutes": 90,
        "operational_gate": "After the first eight, extend the screen to sixteen when the protocol is viable. If both tranches yield zero repeatably co-certified distinct endpoint pairs, stop the fit and diagnose the dominant release or proposal blocker. Otherwise continue up to the cap or an informative fit cohort.",
        "minimum_informative_train_families": 20, "minimum_informative_categories": 2,
        "visual_weight_after_gate": .25, "minimum_worthwhile_joint_success_gain_pp": 10,
        "maximum_strict_delivery_loss_pp": 5,
        "caption_adjudication": "Blind side and method, whole-caption features then finish, allow ties; require repeat preference by matched seed.",
        "vehicle_contact_rule": "Car and bus releases need four mounted contacts at opposed axle stations with body above hubs. Aircraft and furniture use a freestanding table; an explicitly wheeled aircraft needs contacted wheels.",
        "kit": False, "catalogue_rescue": False, "provided_cad": False,
    }


def budget_for(case, protocol):
    size = case["size_band"]
    return {"max_new_tokens": protocol["decode_max_tokens"][size], "seconds": protocol["decode_max_seconds"][size],
            **{key: protocol[key] for key in ("temperature", "top_k", "top_p")}}


def make_ledger(protocol):
    limit = protocol["checks_per_rollout"]
    return OPSDLedger(monotonic() + protocol["check_wall_seconds_per_rollout"],
                      InferenceConfig(placement_limit=limit, geometry_limit=limit, check_limit=limit))


def pair_lines(text):
    lines = text.splitlines(keepends=True)
    return ["".join(lines[i:i+2]) for i in range(0, len(lines), 2)]


class PrefixGuard(StoppingCriteria):
    """Check completed actions while generating without changing the native token distribution."""

    def __init__(self, tokenizer, prompt_length, prefix, assembly_frame, protocol, profile):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.newline = tokenizer.encode("\n", add_special_tokens=False)[0]
        self.starts_empty = not prefix.depth
        self.assembly_frame = assembly_frame
        self.profile = profile
        self.ledger = make_ledger(protocol)
        self.state = prefix
        self.states = []
        self.events = []
        self.stop = None
        self.inline_seconds = 0.0

    def observe(self, text, *, final=False):
        if self.stop is not None:
            return
        actions = steps(text) if self.starts_empty else pair_lines(text)
        index = len(self.events)
        for i, action in enumerate(actions[index:], index):
            required_lines = 1 if self.starts_empty and i == 0 else 2
            if not final and action.count("\n") < required_lines:
                break
            if not self.ledger.available():
                self.events.append({"action": action, "geometry": "replay_budget", "accepted": False})
                self.stop = "replay_budget"
                return
            candidate, proof = try_action(self.state, action, self.assembly_frame, self.ledger, self.profile)
            self.events.append(proof)
            if candidate is None:
                self.stop = "prefix_rejected"
                return
            self.state = candidate
            self.states.append(candidate)

    def __call__(self, input_ids, scores, **kwargs):
        if int(input_ids[0, -1]) == self.newline:
            started = monotonic()
            text = self.tokenizer.decode(input_ids[0, self.prompt_length:].tolist(), skip_special_tokens=True)
            self.observe(text)
            dt = monotonic() - started
            self.inline_seconds += dt
        return self.stop is not None


def endpoint_receipt(state, case, release_frame, profile, cache, assets):
    graph = released_graph(state, release_frame)
    order = tuple(range(state.depth))
    if not matches_design(graph, state.graph, order):
        return {"status": "release_changed_design"}
    endpoint = record_endpoint(graph, profile, profile_fingerprint(profile), cache)
    required = set()
    intent = None
    if case["category"] in ("car", "bus"):
        wheels, down, intent = intended_vehicle_pose(graph)
        required = set(wheels)
        if intent is None and not np.allclose(down, [0, 1, 0], atol=.08):
            intent = "declared_pose_disagrees_with_axles"
    elif case["category"] == "aircraft" and re.search(r"\b(?:wheels|landing gear)\b", case["caption"], re.I):
        names = bricknet.load_catalog().id_to_name
        required = {i for i, pid in enumerate(graph.part_ids) if names[pid].startswith(("wheel ", "tyre "))
                    and "holder" not in names[pid]}
        if len(required) < 2:
            intent = "landing_wheel_support_unresolved"
    contacts = contacted_support_parts(graph, required, endpoint["floor_contact_parts"])
    valid_contact = bool(endpoint["floor_contact_parts"]) and contacts == required and intent is None
    status = "released" if valid_contact and endpoint["status"] == endpoint["sat"]["status"] == endpoint["pybullet"]["status"] == "PASS" else "release_rejected"
    record = {"status": status, "endpoint": endpoint, "support_issue": intent,
              "required_support_parts": sorted(required), "contacted_support_parts": sorted(contacts),
              "assembly_to_release_rotation": (frame_rotation(release_frame) @ state.rotation.T).tolist()}
    if status == "released":
        cad = bricknet.graph_to_ldr(graph)
        digest = hashlib.sha256("\n".join(sorted(cad.splitlines())).encode()).hexdigest()
        dest = assets / f"{digest}.ldr"
        if not dest.exists():
            assets.mkdir(parents=True, exist_ok=True)
            dest.write_text(cad)
        record.update(released_cad_sha256=digest, released_cad_path=str(dest), render_id=digest)
    return record


def completion(model, tokenizer, state, case, assembly, release, seed, protocol, profile, cache, assets):
    prompt = release_prompt_ids(tokenizer, case["caption"], assembly, release, state.text)
    guard = PrefixGuard(tokenizer, len(prompt), state, assembly, protocol, profile)
    row = native_draw(model, tokenizer, prompt, seed, budget_for(case, protocol),
                      protocol["checkpoint"]["generation_eos_token_ids"], guard)
    final, events = guard.state, guard.events
    available = final.depth >= protocol["minimum_eos_parts"]
    if guard.stop:
        status = guard.stop
    elif row["stop_reason"] != "eos":
        status = "incomplete_native_ending"
    else:
        status = "eligible_for_endpoint" if available else "premature_eos"
    row.update(seed=seed, status=status, parts=final.depth, extension_prefixes=events, costs=costs(guard.ledger),
               prompt_tokens=len(prompt), program=final.text)
    if status == "eligible_for_endpoint":
        row.update(endpoint_receipt(final, case, release, profile, cache, assets))
    return row


def collect_state(model, tokenizer, case, state, stage, assembly, release, protocol, profile, cache, assets):
    prompt = release_prompt_ids(tokenizer, case["caption"], assembly, release, state.text)
    conditioned = format_release_caption(case["caption"], assembly, release)
    seed = seed_for(f"{protocol['discovery_seed']}/{assembly}/{release}/{stage}", case["family"])
    started = monotonic()
    proposals = sample_proposals_with_logps(model, tokenizer, conditioned, None, state.text, seed,
                                           width=protocol["proposal_draws_per_state"], depth=state.depth)
    proposal_seconds = monotonic() - started
    tried = []
    dedup = set()
    ledger = make_ledger(protocol)
    reward_cfg = RewardConfig(min_eos_parts=protocol["minimum_eos_parts"])
    for offer in proposals:
        action, eos, token_ids = offer["text"], offer["eos"], offer["token_ids"]
        if not (eos or offer["complete"]) or not token_ids:
            continue
        if not eos and state.text and not stable_boundary(tokenizer, state.text, action):
            continue
        key = (eos, action)
        if key in dedup or len(tried) >= protocol["distinct_actions_per_state"]:
            continue
        dedup.add(key)
        receipt = None
        branches = []
        if eos and state.depth >= reward_cfg.min_eos_parts:
            endpoint = endpoint_receipt(state, case, release, profile, cache, assets)
            branches = [{**endpoint, "seed": branch_seed, "stop_reason": "immediate_eos", "model_seconds": 0.0,
                         "parts": state.depth, "program": state.text} for branch_seed in protocol["continuation_seeds"]]
        if not eos:
            nxt, receipt = try_action(state, action, assembly, ledger, profile)
            if nxt is not None:
                branches = [completion(model, tokenizer, nxt, case, assembly, release, branch_seed, protocol,
                                       profile, cache, assets) for branch_seed in protocol["continuation_seeds"]]
        lookahead = None
        if not eos and branches:
            lookahead = {"any_pass": any(b["extension_prefixes"] and b["extension_prefixes"][0]["accepted"] for b in branches),
                         "valid_eos": any(b["stop_reason"] == "eos" and not b["extension_prefixes"] and
                                          b["parts"] >= reward_cfg.min_eos_parts for b in branches),
                         "budget_exhausted": all(b["stop_reason"] in ("timeout", "token_cap") and
                                                 not b["extension_prefixes"] for b in branches)}
        label, reward = label_move(receipt, lookahead, depth=state.depth, depth_limit=protocol["checks_per_rollout"],
                                   is_eos=eos, cfg=reward_cfg)
        tried.append({"candidate_source": "stock_4b", "deduplication_key": hashlib.sha256(repr(key).encode()).hexdigest(),
                      "action": action, "is_eos": eos, "token_ids": token_ids, "ref_token_logps": offer["ref_token_logps"],
                      "label": label, "reward": reward, "immediate_admissible": bool(branches), "immediate_receipt": receipt,
                      "lookahead": lookahead, "endpoints": branches})
    return {"family": case["family"], "category": case["category"], "size_band": case["size_band"],
            "caption": case["caption"], "frame": assembly, "prefix": state.text, "depth": state.depth,
            "prompt_ids": prompt, "stage": stage, "proposal_seed": seed, "raw_proposals": proposals,
            "proposal_seconds": proposal_seconds, "tried_moves": tried,
            "release_supervision": {"schema": RELEASE_SCHEMA_V1, "release_frame": release,
                                    "continuation_seeds": protocol["continuation_seeds"], "preferences": []}}


def collect_family(model, tokenizer, case, protocol, profile, assets):
    started = monotonic()
    collected, auditions, traces = [], [], []
    cache = {}
    for assembly, release in protocol["rotation_hypotheses"]:
        seed = seed_for(f"trajectory/{protocol['discovery_seed']}/{assembly}/{release}", case["family"])
        prompt = release_prompt_ids(tokenizer, case["caption"], assembly, release, "")
        guard = PrefixGuard(tokenizer, len(prompt), AssemblyState(), assembly, protocol, profile)
        draw = native_draw(model, tokenizer, prompt, seed, budget_for(case, protocol),
                           protocol["checkpoint"]["generation_eos_token_ids"], guard)
        auditions.append((guard.state.depth, assembly, release, guard.states))
        traces.append({**draw, "seed": seed, "assembly_frame": assembly, "release_frame": release,
                       "strict_parts": guard.state.depth, "prefixes": guard.events, "costs": costs(guard.ledger)})
        collected.append(collect_state(model, tokenizer, case, AssemblyState(), "root", assembly, release,
                                       protocol, profile, cache, assets))
    depth, assembly, release, states = max(auditions, key=lambda row: row[0])
    if depth:
        collected.append(collect_state(model, tokenizer, case, states[min(depth, 3) - 1], "early", assembly, release,
                                       protocol, profile, cache, assets))
    if depth > 3:
        collected.append(collect_state(model, tokenizer, case, states[-1], "deepest", assembly, release,
                                       protocol, profile, cache, assets))
    seconds = sum(t["model_seconds"] for t in traces) + sum(
        row["proposal_seconds"] + sum(e["model_seconds"] for move in row["tried_moves"] for e in move["endpoints"])
        for row in collected)
    return {"case": case, "root_traces": traces, "states": collected, "model_seconds": seconds,
            "wall_seconds": monotonic() - started}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int, default=8)
    args = cli.parse_args()
    base_folder = args.manifest.parent
    folder = base_folder / "early_replay"
    panel_path = base_folder / "panel.json"
    panel = json.loads(panel_path.read_text())
    protocol = survey_protocol(base_folder, json.loads(args.manifest.read_text()), panel_path)
    registered = folder / "pair_yield_protocol.json"
    if registered.is_file():
        assert json.loads(registered.read_text()) == protocol, "Frozen collection inputs changed"
    else:
        write_json(registered, protocol)
    profile = load_opsd_profile(protocol["profile"])
    model, tokenizer = load_base_model("4b")
    collected_dir = folder / "pair_yield"
    previous_seconds = sum(json.loads(path.read_text())["model_seconds"] for path in collected_dir.glob("*.json"))
    for case in panel["train"][args.start:args.end]:
        path = collected_dir / f"{case['family']}.json"
        if path.exists():
            continue
        if previous_seconds / 60 >= protocol["maximum_screen_model_minutes"]:
            print("Screen model-minute cap reached", flush=True)
            break
        row = collect_family(model, tokenizer, case, protocol, profile, folder / "paired_cad")
        write_json(path, row)
        previous_seconds += row["model_seconds"]
        print(case["source_id"], case["category"], case["size_band"], len(row["states"]), round(row["model_seconds"], 2), flush=True)


if __name__ == "__main__":
    main()

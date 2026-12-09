"""Frozen Week 3 inputs, execution guards, and paired evaluation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from audit_dpop_gates import online_load_calls
from checked_io import save
from controller import Assembly, generate, realize
from diagnose_quality_gate import committed_sources
from generate import policy_for
from joint_coverage import JointMenus
from procedure_model import steps
from stage12_run import certify, evaluate
from stage22b_common import load_merged_model
from stage23_eval import first_proposals, interval_table, summarize, table
from stage23b_screen import route_draft
from visual_scores import MODELS, checkpoint
from week2 import (BASE, DEV, EXCLUSION, FIT_SOURCE, LIMITS, PROFILES, RETRIEVAL, TABLE,
                   endpoint_path, fingerprint, read, recount, require_reference)

OUT = Path("outputs/thesis_physics/physbrick_week3_confirmation_20261209")
SEALED = DEV.with_name("confirmation_cohort_SEALED.json")
PRIMARY = OUT / "stage31_primary"
BASELINES = OUT / "stage32_baselines"
SECONDARY = OUT / "stage33_secondary"
BASE_REF = "base_ref"
MIXED = "dpop_mixed_mid"
COLLISION = "dpop_collision_mid"
WINNER = "winner_sft_noeos_150"
EQUILIBRIUM = "dpop_eq_mid"
WIDE = "physbrick_w4"
NARROW = "physbrick_w4r2"
GEOMETRY = "geom_only_w4"
FIXED = "fixed_root_w4"
SEEDS = (0, 1)
COSTS = ("draws", "placements", "checks", "seconds")
VQA_MARGIN = -.01
PASS_STATES = ("PASS", "FAIL", "UNKNOWN", "EMPTY")
SCORER_MODELS = {
    "siglip": ["google/siglip2-giant-opt-patch16-384", "a713301b217d38485fb2204c808367d10bc3cc40"],
    "vqa": ["Qwen/Qwen2-VL-7B-Instruct", "eed13092ef92e448dd6875b2a00151bd3f7db0ac"],
    "dino": ["facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"],
}
MANIFEST = {
    "outputs/thesis_physics/physbrick_week2_run_20261208/stage20_base/decision.json":
        "283330634c22c99e2d7c2282e849d287508079dabb0f6be6e380d4f3b594d0ce",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter/adapter_model.safetensors":
        "f644b9e4b41fc1a7b5af7aa0e5cd3e606f0e7f63997808b10f399f3afd814ee8",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter/adapter_config.json":
        "2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_collision_mid/step_150/adapter/adapter_model.safetensors":
        "18ec1cab4485ff621c1b9604d1790817d00bb3c3287a3363443890bf33374125",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_collision_mid/step_150/adapter/adapter_config.json":
        "2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c",
    "outputs/thesis_physics/physbrick_dpop_run_20261208/stage22b_train/winner_sft_noeos/step_150/adapter/adapter_model.safetensors":
        "cd92c6c36f2249a1a5ee1bb1aee097bdfb7e785d1cf0856e8b76d171610d0976",
    "outputs/thesis_physics/physbrick_dpop_run_20261208/stage22b_train/winner_sft_noeos/step_150/adapter/adapter_config.json":
        "d982f43b71facea2644cc3ff5c65ec670a79ef16301a1b9f5a4a186d30d0e7e7",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_eq_mid/step_150/adapter/adapter_model.safetensors":
        "45730086fa486edb04e215ef24e3a49961ce324d1916afab7853b46338ce6f39",
    "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_eq_mid/step_150/adapter/adapter_config.json":
        "2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c",
    "outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_attachment_table.json":
        "23f315dbc972a0dc40c4b263ee72c85489129ecd4ca4cc5718ac978388b42af2",
    "outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_joint_profiles.json":
        "2e3d82d48d13237e51058098ba86e130c17b5fd4f8277b7ed4ce9c646636a8e9",
    "outputs/thesis_physics/physbrick_week2_run_20261208/stage24_retrieval/bank.json":
        "9dc53eb187716bf9ced0ed370f03b6d704a6b72e09704da7340eba0fd8fa4998",
    "outputs/thesis_physics/physbrick_week1_20261208/cohort/dev_cohort.json":
        "8127e4f337687bc9b100bd6e5ead5e2ac12271a61fba70a95d130f19041ed8fe",
    "outputs/thesis_physics/physbrick_week1_20261208/cohort/train_exclusion_inputs.json":
        "67b6a13dedc9c4b4f6bbe76bd79a14e6335872cda5a21432233d5a9c2698dfd1",
    "experiments/briconstrain_20261207/visual_inputs.py":
        "5521bff92a54fcbdbc9e201e1f4350523de2272af2fbd8afdde32577ce8ec60d",
    "experiments/briconstrain_20261207/visual_scores.py":
        "d7acee964ae68d9b2d91834df88c530a2394839dbf3b6727ca03ca7e6849b11e",
    "experiments/physbrick_week1/stage12_run.py":
        "c09f32a33c554dc1b514fcba99f2401d11f4ff7437473d45c967438f9310bc63",
    "experiments/briconstrain_20261207/decoding.py":
        "a44726002bb9d182b04ec788644a0f4c6a09d4ba93ea737bb8525b9e226f69fd",
    "experiments/briconstrain_20261207/controller.py":
        "b1b7412511193dd5383b57bc0b5476d2a8d656ba5f9db69d4b3d5131b35d400e",
    "src/e2brick_plus/articulated_physics.py":
        "5f99ac6e0a2a27674f840448b20165d2ab45b399fab3532cbc186fbb78738956",
    "src/e2brick_plus/future_mechanics.py":
        "e5b6904276f9b0618f99a077b191e9a7b4f82b5fd28478e9a86e9dae81082708",
    "data/physical_properties/bricknet_training_cog_v3/checker_profile.json":
        "14de7aa95e4c90dc6d50394c576f38988a68fd586d60822995bbc9ae2d1d14aa",
}


class Arm(NamedTuple):
    regime: str
    name: str
    mode: str
    width: int
    root_width: int | None
    native_first: bool
    root_select: bool
    mechanics: bool
    bank: Path | None


def native_arm(regime, name, width):
    return Arm(regime, name, "native", width, None, False, False, True, None)


def catalogue_arm(regime, name, *, mode="catalogue", bank=None):
    width, root_width = (2, 4) if regime == NARROW else (4, None)
    return Arm(regime, name, mode, width, root_width, True, regime != FIXED, regime != GEOMETRY, bank)


def verify_frozen_manifest():
    observed = {name: fingerprint(Path(name)) for name in MANIFEST}
    for path, expected in MANIFEST.items():
        if observed[path] != expected:
            raise ValueError(f"Frozen input SHA-256 mismatch: {path}")
    assert require_reference() == "bricknet_sft"
    assert {key: list(value) for key, value in MODELS.items()} == SCORER_MODELS
    for metric, (_, revision) in SCORER_MODELS.items():
        folder = checkpoint(metric)
        assert folder.is_dir() and folder.name == revision, (metric, folder)
    return observed


def runner_hashes():
    folder = Path(__file__).parent
    paths = sorted(folder.glob("*.py"))
    assert {path.name for path in paths} == {
        "week3_common.py", "test_stage30_preflight.py", "stage31_primary.py",
        "stage32_baselines.py", "stage33_secondary.py", "stage34_finalize.py",
    }
    return {path.name: fingerprint(path) for path in paths}


def require_preflight_receipt():
    path = OUT / "stage30_preflight.json"
    if not path.is_file():
        raise ValueError("Stage 3.0 preflight receipt is required")
    receipt = read(path)
    assert receipt["passed"] is True and receipt["confirmation_access"] == "NONE_IN_THIS_EXECUTION"
    assert receipt["manifest_sha256"] == verify_frozen_manifest()
    assert receipt["runner_sha256"] == runner_hashes()
    assert receipt["scorer_models"] == SCORER_MODELS
    return fingerprint(path)


def load_sealed_cohort(authorize_unseal: bool, *, out_dir: Path):
    if not authorize_unseal:
        raise PermissionError("Confirmation cohort is SEALED. Pass --authorize-unseal only after explicit written sign-off.")
    preflight_hash = require_preflight_receipt()
    source = SEALED.read_bytes()
    cohort = json.loads(source)
    dev = {case["family"] for case in read(DEV)["cases"]}
    families = {case["family"] for case in cohort["cases"]}
    assert len(cohort["cases"]) == len(families) == 94 and len(dev) == 50
    assert len({case["id"] for case in cohort["cases"]}) == 94
    assert not families & dev
    assert families | dev == set(read(EXCLUSION)["family_ids"])
    bank = read(RETRIEVAL / "bank.json")
    comparison_sets = {
        "dev": dev,
        "attachment_train": set(read(FIT_SOURCE)["fit_families"]),
        "harvest_train": {case["family"] for case in read(BASE / "harvest_cohort.json")["cases"]},
        "reserve_train": set(read(BASE / "reserve_pool.json")["family_ids"]),
        "retrieval_train": {row["family"] for kind in ("single", "linked") for row in bank[kind]},
    }
    assert len(comparison_sets["attachment_train"]) == 50892 and len(comparison_sets["retrieval_train"]) == 183
    overlaps = {name: len(families & other) for name, other in comparison_sets.items()}
    assert not any(overlaps.values()), overlaps
    identity = dict(cohort_sha256=hashlib.sha256(source).hexdigest(), family_count=len(families),
                    overlaps=overlaps, preflight_sha256=preflight_hash)
    path = out_dir / "unseal_receipt.json"
    if path.exists():
        archived = read(path)
        assert archived == identity | {"unsealed_utc": archived["unsealed_utc"]}
    else:
        save(path, identity | {"unsealed_utc": datetime.now(timezone.utc).isoformat()})
    return cohort


def stage_arguments(description, *, routing=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--authorize-unseal", action="store_true")
    parser.add_argument("--resume", action="store_true")
    if routing:
        parser.add_argument("--include-root-routing", action="store_true")
    args = parser.parse_args()
    if not args.authorize_unseal:
        parser.error("explicit written sign-off and --authorize-unseal are required")
    return args


def register_once(path, value):
    if path.exists():
        assert read(path) == value, f"Registration mismatch: {path}"
    else:
        save(path, value)


def start_stage(args, path, *, prerequisites=(), options=None):
    if path.exists() and not args.resume:
        raise FileExistsError(f"Use --resume for {path}")
    for receipt in prerequisites:
        if not receipt.is_file():
            raise FileNotFoundError(f"Complete prior stage first: {receipt}")
    cohort = load_sealed_cohort(args.authorize_unseal, out_dir=OUT)
    register_once(path / "stage_registration.json", {
        "cohort_role": "sealed_confirmation_94",
        "preflight_sha256": fingerprint(OUT / "stage30_preflight.json"),
        "unseal_receipt_sha256": fingerprint(OUT / "unseal_receipt.json"),
        "prerequisites": {str(receipt): fingerprint(receipt) for receipt in prerequisites},
        "options": options or {},
    })
    return cohort


def pinned_policies():
    adapters = {}
    for arm, folder in ((MIXED, MIXED), (COLLISION, COLLISION), (EQUILIBRIUM, EQUILIBRIUM), (WINNER, "winner_sft_noeos")):
        path, = (Path(name) for name in MANIFEST if name.endswith(f"/{folder}/step_150/adapter/adapter_model.safetensors"))
        adapters[arm] = (path.parent, MANIFEST[str(path)])
    return {BASE_REF: (None, None), **adapters}


def load_endpoint_checked(path, case, seed, *, mechanics_online: bool):
    row = read(path)
    assert (row["family"], row["caption"], row["seed"]) == (case["family"], case["caption"], seed)
    assert row["mechanics_online"] == mechanics_online
    recount(row)
    depth = row["depth"]
    assert len(row["replay"]) == depth
    assert np.isfinite(row["seconds"]) and 0 <= row["seconds"] <= LIMITS["seconds"]
    audit, replay = row["offline_audit"], row["replay"]
    if not mechanics_online:
        assert row["checks"] == 0
    assert path.with_suffix(".ldr").is_file() == bool(depth)
    if not depth:
        assert audit["status"] == "EMPTY" and audit["depth_checked"] == 0
        assert audit["first_failing_depth"] is None
    elif audit["status"] == "PASS":
        assert audit["depth_checked"] == depth and audit["first_failing_depth"] is None
        assert all(step["load"]["status"] == "PASS" for step in replay)
    else:
        assert not mechanics_online and audit["status"] in {"FAIL", "UNKNOWN"}
        checked = audit["depth_checked"]
        assert checked == audit["first_failing_depth"] and 1 <= checked <= depth
        assert all(step["load"]["status"] == "PASS" for step in replay[:checked - 1])
        assert replay[checked - 1].get("load", {}).get("status", "FAIL") == audit["status"]
        assert all(step["geometry"] == "NOT_RUN" for step in replay[checked:])
        assert row["offline_geometry"]["calls"] == depth
    return row


def run_interleaved_block(out_root, cohort_path, reference, deck_specs, policies, models, *,
                         cohort_role="sealed_confirmation_94", seeds=SEEDS, after_case=None, root_routes=None):
    """Resume registered endpoints by identity. The after_case hook is used by the DEV smoke test."""
    routes = root_routes or {}
    cohort = read(cohort_path)
    cases = cohort["cases"]
    assert len({(spec.regime, spec.name) for spec in deck_specs}) == len(deck_specs)
    for regime in dict.fromkeys(spec.regime for spec in deck_specs):
        specs = [spec for spec in deck_specs if spec.regime == regime]
        root = out_root / regime
        policies_used = {name for spec in specs for name in routes.get(spec.name, (spec.name,))}
        config = dict(
            cohort_role=cohort_role, source_cohort_sha256=fingerprint(cohort_path),
            reference=reference, limits=LIMITS, seeds=list(seeds), mode="interleaved",
            deck=[list(spec[:-1]) + [str(spec.bank) if spec.bank else None] for spec in specs],
            adapters={name: policies[name][1] for name in sorted(policies_used)},
            root_routes={spec.name: list(routes[spec.name]) for spec in specs if spec.name in routes},
            input_sha256={str(path): MANIFEST[str(path)] for path in (TABLE, PROFILES, *{s.bank for s in specs if s.bank})},
        )
        register_once(root / "registration.json", config)
        register_once(root / "dev_cohort.json", cohort)
    table_data = read(TABLE)
    pairs = JointMenus(read(PROFILES)).get
    banks = {path: read(path) for path in {spec.bank for spec in deck_specs if spec.bank}}
    for i, case in enumerate(cases):
        for seed in seeds:
            offset = (2 * i + seed) % len(deck_specs)
            for spec in deck_specs[offset:] + deck_specs[:offset]:
                path = endpoint_path(out_root / spec.regime, spec.name, case, seed)
                body_name, *root_name = routes.get(spec.name, (spec.name,))
                adapter_hash = policies[body_name][1]
                metadata = dict(arm=spec.name, adapter=adapter_hash, queue_limit=spec.width,
                                root_queue_limit=spec.root_width, native_first=spec.native_first,
                                root_select=spec.root_select, mechanics_online=spec.mechanics)
                if path.exists():
                    row = load_endpoint_checked(path, case, seed, mechanics_online=spec.mechanics)
                    assert all(row[key] == expected for key, expected in metadata.items()), path
                    continue
                assert spec.native_first == (spec.mode != "native")
                for name in [body_name, *root_name]:
                    adapter = policies[name][0]
                    if adapter not in models:
                        models[adapter] = load_merged_model(reference, adapter)
                model, tokenizer = models[policies[body_name][0]]
                draft, menu, pending = policy_for(model, tokenizer, spec.mode, table_data, banks.get(spec.bank, {}),
                                                  seed, pair_menu=pairs, native_first=spec.native_first)
                routed = []
                if root_name:
                    root, = root_name
                    assert spec.mode == "native" and spec.width == 1
                    root_draft, _, _ = policy_for(*models[policies[root][0]], "native", table_data, {}, seed, pair_menu=pairs)
                    draft = route_draft(draft, root_draft, routed, body_arm=body_name, root_arm=root)
                state, row = generate(case["caption"], draft, policy=menu, seed=seed, mechanics=spec.mechanics,
                                      root_select=spec.root_select, pending_requirement=pending,
                                      queue_limit=spec.width, root_queue_limit=spec.root_width,
                                      record_draws=True, full_slates=True, **LIMITS)
                row.update(metadata, caption=case["caption"], family=case["family"], seed=seed)
                if root_name:
                    row["routed_calls"] = routed
                recount(row)
                assert np.isfinite(row["seconds"]) and row["seconds"] <= LIMITS["seconds"], path
                assert spec.mechanics or row["checks"] == 0
                certify(path, state, row, spec.mechanics)
        if after_case:
            after_case(i, case)
        if (i + 1) % 5 == 0 or i + 1 == len(cases):
            print(f"{out_root.name}: completed {i + 1}/{len(cases)} families", flush=True)


def release_models(models):
    models.clear()
    gc.collect()
    torch.cuda.empty_cache()


def verify_scored_regime(regime_root, arms, *, mechanics_map):
    cases = {case["family"]: case for case in read(regime_root / "dev_cohort.json")["cases"]}
    config = read(regime_root / "registration.json")
    specs = {spec[1]: Arm(*spec) for spec in config["deck"]}
    assert set(arms) == specs.keys() == mechanics_map.keys()
    expected = {(arm, family, seed) for arm in arms for family in cases for seed in SEEDS}
    observed = set()
    for vis in read(regime_root / "visual/endpoints.json"):
        arm, family, seed = vis["arm"], vis["family"], vis["seed"]
        case = cases[family]
        key = (arm, family, seed)
        assert key not in observed and key in expected
        observed.add(key)
        path = endpoint_path(regime_root, arm, case, seed)
        assert Path(vis["endpoint"]) == path.resolve() and fingerprint(path) == vis["endpoint_sha256"]
        row = load_endpoint_checked(path, case, seed, mechanics_online=mechanics_map[arm])
        spec = specs[arm]
        body, *_ = config["root_routes"].get(arm, (arm,))
        assert (row["arm"], row["adapter"], row["queue_limit"], row["root_queue_limit"],
                row["native_first"], row["root_select"], row["mechanics_online"]) == (
                    arm, config["adapters"][body], spec.width, spec.root_width,
                    spec.native_first, spec.root_select, spec.mechanics)
        assert (row["offline_audit"]["status"] == "PASS") == vis["nominal"] and vis["caption"] == case["caption"]
        yield vis, row
    assert observed == expected, regime_root


def score_and_collect_regime(regime_root, arms, *, mechanics_map, evaluate_visuals=True):
    if evaluate_visuals:
        evaluate(regime_root, list(arms))
    groups = {arm: {} for arm in arms}
    statuses = {arm: Counter({key: 0 for key in PASS_STATES}) for arm in arms}
    totals = {arm: Counter() for arm in arms}
    for vis, row in verify_scored_regime(regime_root, arms, mechanics_map=mechanics_map):
        arm = vis["arm"]
        audit = row["offline_audit"]
        status = audit["status"]
        statuses[arm][status] += 1
        totals[arm].update({
            "offline_mechanics_geometry_calls": audit["geometry_calls"],
            "offline_mechanics_checks": audit["checks"], "offline_mechanics_seconds": audit["seconds"],
            "offline_geometry_calls": row.get("offline_geometry", {}).get("calls", 0),
            "offline_geometry_seconds": row.get("offline_geometry", {}).get("seconds", 0.),
        })
        checked = sum(step.get("load", {}).get("status") == "PASS" for step in row["replay"])
        committed = committed_sources(row)
        stable = status == "PASS"
        metrics = {key: (row[key], 1) for key in (*COSTS, "model_calls", "decoder_seconds", "geometry_calls")}
        memory_checks = [check for menu in row["menus"] if menu["mode"] == "checked_memory"
                         for attempt in menu["attempts"] for check in attempt.get("checks", ())]
        check_record = row | {"trace": [*row["trace"], {"steps": memory_checks}]}
        metrics.update(
            all_prefix_pass=(stable, 1), empty_start=(row["depth"] == 0, 1),
            second_piece=(checked >= 2, 1), checked_parts=(checked, 1),
            load_check_seconds=(sum(r["check_seconds"] for r in online_load_calls(check_record)), 1),
            rescue_commits=(committed["catalogue_rescue"], 1), rotated_start_commits=(committed["rotated_start"], 1),
            committed_retrieval=(sum(e["committed"] and "donor" in e for e in row["trace"]), 1),
            pool_exhausted_count=(row["stop"] == "candidate_pool_exhausted", 1),
            eos_rate=(stable and row["stop"] == "eos", 1),
            early_eos_le4_count=(row["stop"] == "eos" and row["depth"] <= 4, 1),
            equilibrium_failure_rate=(audit["reason"] == "equilibrium_infeasible", int(row["depth"] > 0)),
        )
        metrics.update({f"{key}_per_part": (row[key], checked) for key in ("draws", "placements", "checks")})
        for name in MODELS:
            raw = vis[name] if vis[name] is not None else 0.
            assert np.isfinite(raw)
            metrics[f"raw_{name}"] = (raw, 1)
            metrics[f"raw_{name}_available"] = (raw, int(vis[name] is not None))
            metrics[f"checked_{name}"] = (raw if stable else 0., 1)
        assert metrics["checked_vqa"][0] == vis["checked_vqa"]
        first = first_proposals(row | {"root_select": row["native_first"]})
        actual_checks = row["mechanics_online"]
        metrics.update(first_proposal_geom_pass=(first["geometry"], first["attempts"]),
                       first_proposal_eq_pass=(first["equilibrium"], first["geometry"] if actual_checks else 0),
                       first_proposal_overall_pass=(first["equilibrium"], first["attempts"] if actual_checks else 0))
        groups[arm][(vis["family"], vis["seed"])] = metrics
    return groups, {arm: {"metrics": summarize(group), "offline_audit": statuses[arm],
                          "offline_costs": totals[arm]} for arm, group in groups.items()}


def collect_block(path, specs, *, evaluate_visuals=True):
    groups, summaries = {}, {}
    for regime in dict.fromkeys(spec.regime for spec in specs):
        mechanics = {spec.name: spec.mechanics for spec in specs if spec.regime == regime}
        groups[regime], summaries[regime] = score_and_collect_regime(
            path / regime, list(mechanics), mechanics_map=mechanics, evaluate_visuals=evaluate_visuals)
    return groups, summaries


def _paired_contrast(groups, signs, key, *, n_boot, seed):
    first = groups[0]
    families = sorted({family for family, _ in first})
    assert families and all(set(group) == set(first) for group in groups)
    assert set(first) == {(family, s) for family in families for s in SEEDS}
    generator = np.random.default_rng(seed)
    sample = generator.integers(len(families), size=(n_boot, len(families)))
    arrays = [
        np.array([[group[family, s][key] for s in SEEDS] for family in families], dtype=float).sum(axis=1)
        for group in groups
    ]
    assert all(np.isfinite(array).all() for array in arrays)
    point = [array.sum(axis=0) for array in arrays]
    if any(d == 0 for _, d in point):
        return None
    resampled = [array[sample].sum(axis=1) for array in arrays]
    valid = np.logical_and.reduce([array[:, 1] > 0 for array in resampled])
    estimate = sum(sign * n / d for sign, (n, d) in zip(signs, point))
    intervals = None
    if valid.any():
        bootstrap = sum(sign * array[valid, 0] / array[valid, 1] for sign, array in zip(signs, resampled))
        intervals = np.quantile(bootstrap, [.025, .975]).tolist()
    return dict(delta=float(estimate), interval=intervals, families=len(families), valid_resamples=int(valid.sum()))


def paired_bootstrap_diff(group_a, group_b, key, *, n_boot=10000, seed=20261209):
    return _paired_contrast((group_a, group_b), (1, -1), key, n_boot=n_boot, seed=seed)


def paired_bootstrap_did(a_narrow, a_wide, b_narrow, b_wide, key, *, n_boot=10000, seed=20261209):
    return _paired_contrast((a_narrow, a_wide, b_narrow, b_wide), (1, -1, -1, 1), key,
                            n_boot=n_boot, seed=seed)


def differences(left, right, keys=None):
    keys = keys if keys is not None else next(iter(left.values()))
    return {key: paired_bootstrap_diff(left, right, key) for key in keys}


def replay_with_physics_params(program, rotation, *, strength_scale: float = 1.0, friction: float = 0.5):
    from e2brick_plus.future_mechanics import evaluate as evaluate_physics
    from e2brick_plus.thesis_physics import thesis_profile

    profile = thesis_profile() | {"strength_scale": strength_scale, "friction": friction}
    state = Assembly()
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    minimum = None
    for depth, action in enumerate(steps(program), 1):
        state, reason = realize(state, action, rotation)
        if state is None:
            return dict(status="FAIL", depth_checked=depth, first_failing_depth=depth,
                        reason=reason, min_capacity_multiplier=minimum)
        verdict = evaluate_physics(state.graph, Path("data/resources"), profile)
        physics = verdict.get("physics", {})
        multiplier = physics.get("minimum_capacity_multiplier", physics.get("connector_load", {}).get("minimum_capacity_multiplier"))
        if multiplier is not None and np.isfinite(multiplier):
            minimum = multiplier if minimum is None else min(minimum, multiplier)
        if verdict["status"] != "PASS":
            return dict(status=verdict["status"], depth_checked=depth, first_failing_depth=depth,
                        reason=verdict["reason"], min_capacity_multiplier=minimum)
    return dict(status="PASS" if state.depth else "EMPTY", depth_checked=state.depth,
                first_failing_depth=None, reason=None, min_capacity_multiplier=minimum)


def assert_replay_parity(replay, audit):
    for key in ("status", "depth_checked", "first_failing_depth"):
        assert replay[key] == audit[key], (key, replay, audit)


def assert_proposal_parity(left, right):
    def proposals(row):
        result = {}
        for receipt in row["menus"]:
            if receipt["mode"] == "proposal_batch":
                key = receipt["prefix"], receipt["width"]
                assert key not in result
                result[key] = json.dumps(receipt["draws"], ensure_ascii=False, separators=(",", ":")).encode()
        return result

    a, b = proposals(left), proposals(right)
    shared = a.keys() & b.keys()
    assert ("", 4) in shared
    assert all(a[key] == b[key] for key in shared)
    return len(shared)


TABLE_METRICS = ("all_prefix_pass", "second_piece", "checked_parts", "checked_vqa", "checked_siglip",
                 "checked_dino", "first_proposal_overall_pass", *COSTS, "placements_per_part", "checks_per_part")


def write_results(path, title, summaries, contrasts, *, observations=(), **extra):
    save(path / "results.json", dict(arms=summaries, contrasts=contrasts, **extra))
    report = [f"# {title}", *observations]
    for regime, arms in summaries.items():
        metrics = TABLE_METRICS
        if regime == GEOMETRY:
            metrics = (*metrics, "raw_vqa", "raw_siglip", "raw_dino", "equilibrium_failure_rate")
        report.extend([f"## {regime}", table({arm: data["metrics"] for arm, data in arms.items()}, metrics)])
        status_rows = ["| Arm | PASS | FAIL | UNKNOWN | EMPTY | Offline mechanics checks | Offline geometry calls |",
                       "|---|---:|---:|---:|---:|---:|---:|"]
        for arm, data in arms.items():
            values = [data["offline_audit"][key] for key in PASS_STATES]
            values.extend(data["offline_costs"][key] for key in ("offline_mechanics_checks", "offline_geometry_calls"))
            status_rows.append(f"| {arm} | " + " | ".join(map(str, values)) + " |")
        report.append("\n".join(status_rows))
    for label, rows in contrasts.items():
        report.extend([f"## {label}", interval_table({label: {k: v for k, v in rows.items() if v and v["interval"] is not None}})])
    (path / "REPORT.md").write_text("\n\n".join(report) + "\n")

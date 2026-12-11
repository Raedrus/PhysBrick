"""Run paired 4B vehicle generation from empty with table and release certification."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import replace
from math import radians
from pathlib import Path
from shutil import copy2
from time import monotonic

import bricknet

from e2brick_plus.opsd.catalogue import CatalogueRescue
from e2brick_plus.opsd.config import FRAMES, InferenceConfig
from e2brick_plus.opsd.controller import OPSDLedger, make_model_proposer, seed_for
from e2brick_plus.opsd.models import MODEL_PRESETS, _resolve_repo_path, load_base_model
from e2brick_plus.opsd.physics import load_opsd_profile
from experiments.connection_transfer.depth_preview import render_view, triangles

from run_diagnostic import ROOT, certify, save
from search import costs, design_order, fixed_search
from support_release import TablePlan, profile_fingerprint
from vehicle_features import CAT, KIT, WheelIntent, is_tyre, release_choice, wheel_ids

PANEL = ROOT / "wheel_support_diagnostic_20261211/bricknet_style_panel.json"
OUT = ROOT / "assembly_release_pilot_v2_20261211"
ARMS = ("fixed_controller", "pose_order", "pose_order_deferred")
SIZES = {"C01": 24, "C02": 26, "B01": 28, "B02": 30}
BUDGET = InferenceConfig(root_width=4, step_width=4, lookahead_drafts=4, min_eos_parts=12,
                         draw_limit=284, placement_limit=372, geometry_limit=372,
                         check_limit=372, seconds=150)
BUDGET_FIELDS = {"draw_limit": "draws", "placement_limit": "placements",
                 "geometry_limit": "geometry_calls", "check_limit": "checks"}


@contextmanager
def search_slice(ledger, *, draw_limit, concrete_limit, seconds, reserve=0):
    original, deadline = ledger.cfg, ledger.deadline
    room = {field: min(getattr(original, field) - reserve, getattr(ledger, counter) + (
        draw_limit if counter == "draws" else concrete_limit)) for field, counter in BUDGET_FIELDS.items()}
    ledger.cfg = replace(original, **room)
    ledger.deadline = min(deadline, monotonic() + seconds)
    try:
        yield ledger.cfg
    finally:
        ledger.cfg, ledger.deadline = original, deadline


def test_candidate(state, arm, profile, ledger, fingerprint, cache):
    native_order = tuple(range(state.depth))
    review = {"parts": state.depth, "program": state.text, "frame": state.frame, "order_attempts": [],
              "certificates": [], "catalogue_parts": []}
    if not state.depth:
        return None, None, review
    review["catalogue_parts"] = [{"name": CAT.id_to_name[pid], "color": CAT.code_to_color[color]}
                                 for pid, color in zip(state.graph.part_ids, state.graph.colors)]
    review["tread_parts"] = [i for i, row in enumerate(review["catalogue_parts"]) if is_tyre(row["name"])]
    review["wheel_rolling"] = "untested_rigid_endpoint_judge"
    intended, layout = release_choice(state, profile, 4, ledger)
    review["layout"] = layout

    def check(candidate, order, release, wheels):
        plan = TablePlan(candidate.text, candidate.frame, release, tuple(order), tuple(wheels))
        graph, result = certify(candidate, profile, plan=plan, design=state.graph,
                                ledger=ledger, fingerprint=fingerprint, cache=cache)
        review["certificates"].append(result)
        return graph, result

    vehicle_graph = generic_graph = None
    if intended and (arm != "fixed_controller" or intended == state.frame):
        vehicle_graph, result = check(state, native_order, intended, wheel_ids(state.graph))
        if vehicle_graph is not None:
            return vehicle_graph, vehicle_graph, review

    can_order = arm != "fixed_controller" and layout.get("layout_match") and layout["status"] != "budget_exhausted"
    if can_order:
        def complete(candidate, order):
            nonlocal vehicle_graph
            release, resolution = release_choice(candidate, profile, 4, ledger)
            if release is not None:
                vehicle_graph, _ = check(candidate, order, release, wheel_ids(state.graph))
            review.setdefault("reordered_release_poses", []).append(resolution)
            return vehicle_graph is not None

        with search_slice(ledger, draw_limit=0, concrete_limit=85, seconds=35, reserve=state.depth + 2):
            design_order(state, ledger, profile, review["order_attempts"], complete=complete,
                         deferred_parts=wheel_ids(state.graph))
        if vehicle_graph is not None:
            return vehicle_graph, vehicle_graph, review

    generic_graph, _ = check(state, native_order, state.frame, ())
    return vehicle_graph, generic_graph, review


def run_case(case, seed, arm, proposer, profile, rescue, fingerprint):
    started = monotonic()
    cfg = replace(BUDGET, depth_limit=case["piece_allowance"])
    ledger = OPSDLedger(started + cfg.seconds, cfg)
    cache = {}
    runs = []
    best_key = (-1, -1, -1, -1)
    best = None
    for branch in range(2):
        if not ledger.available() or not ledger.draw_limit_remaining():
            break
        features = WheelIntent(4, case["body_color"]) if arm == "pose_order_deferred" else None
        alternate = runs[-1]["review"]["frame"] if runs else None
        frames = tuple(frame for frame in FRAMES if frame != alternate) if branch and arm != "fixed_controller" else FRAMES
        branch_seed = seed if branch == 0 else seed_for(f"{seed}/resume/{branch}", case["caption"])
        with search_slice(ledger, draw_limit=148 if branch == 0 else 136, concrete_limit=168 if branch == 0 else 190,
                          seconds=62, reserve=cfg.depth_limit + 16) as local_cfg:
            state, trace = fixed_search(case["caption"], proposer, local_cfg, branch_seed, profile, rescue,
                                        ledger=ledger, root_frames=frames, features=features)
        vehicle, generic, review = test_candidate(state, arm, profile, ledger, fingerprint, cache)
        runs.append({"seed": branch_seed, "allowed_frames": frames, "search": trace, "review": review})
        graph = vehicle if vehicle is not None else generic
        key = (vehicle is not None, graph is not None, review.get("layout", {}).get("layout_match", False), state.depth)
        if key > best_key:
            best_key, best = key, (len(runs) - 1, graph)
        chassis = features.complete_chassis if features is not None else None
        if vehicle is None and chassis is not None and chassis.text != state.text:
            wheel_graph, _, chassis_review = test_candidate(chassis, arm, profile, ledger, fingerprint, cache)
            runs[-1]["retained_chassis"] = chassis_review
            if wheel_graph is not None:
                best_key, best = (True, True, True, chassis.depth), (len(runs) - 1, wheel_graph)
                runs[-1]["selected_chassis"] = True
                break
        if vehicle is not None:
            break
    actual = costs(ledger)
    assert all(actual[counter] <= getattr(cfg, field) for field, counter in BUDGET_FIELDS.items())
    assert best is not None
    selected, graph = best
    row = {"case": case, "arm": arm, "seed": seed, "branches": runs, "selected_branch": selected,
           "strict_vehicle_release": bool(best_key[0]), "strict_certified_cad": graph is not None,
           "exact_wheel_layout": best_key[2], "parts": best_key[3], "cost": actual,
           "elapsed_seconds": monotonic() - started}
    return graph, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--chassis-only", action="store_true")
    parser.add_argument("--reuse-controls", type=Path, help="Read unchanged controls from a pilot with identical settings")
    args = parser.parse_args()
    if args.chassis_only:
        from chassis_qualification import run

        run(args.out)
        return
    cases = [{**{key: val for key, val in case.items() if key != "native_target_parts"},
              "piece_allowance": SIZES[case["id"]], "body_color": "red" if case["id"].endswith("01") else "yellow"}
             for case in json.loads(PANEL.read_text())["cases"] if case["id"] in SIZES]
    preset = MODEL_PRESETS["4b"]
    profile = load_opsd_profile()
    fingerprint = profile_fingerprint(profile)
    manifest = {"cases": cases, "arms": ARMS, "checkpoint": preset, "decoder_dtype": "bfloat16",
                "checkpoint_paths": [str(_resolve_repo_path(model)) for model in [preset["base_repo"], *preset["adapters"]]],
                "budget_per_attempt": BUDGET.to_dict(), "stop_parts": "case piece_allowance is an upper bound",
                "first_branch_limits": {"native_draws": 148, "concrete": 168, "seconds": 62},
                "second_branch_limits": {"native_draws": 136, "concrete": 190, "seconds": 62},
                "inventory": "Shared BrickNet catalogue. The deferred arm prioritizes the listed catalogue parts.",
                "prioritized_parts": KIT, "feature_search": "paired carrier geometry, opposing rim ports, release contact retention",
                "profile_sha256": fingerprint, "source_panel": str(PANEL),
                "contact_contract": "four explicit road wheels in two opposed pairs at distinct stations and all supporting the release",
                "caption_review": "manual inspection of certified CAD, orthographic views, positions and part declarations",
                "root": "empty for every branch and all arms", "hardware": "no robot execution"}
    if args.reuse_controls:
        manifest["control_source"] = str(args.reuse_controls)
        previous = json.loads((args.reuse_controls / "protocol.json").read_text())
        for key in ("cases", "arms", "checkpoint", "checkpoint_paths", "decoder_dtype", "budget_per_attempt",
                    "first_branch_limits", "second_branch_limits", "profile_sha256", "source_panel"):
            assert previous[key] == json.loads(json.dumps(manifest[key])), f"Control protocol mismatch for {key}"
    protocol = args.out / "protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_text()) == json.loads(json.dumps(manifest)), "Protocol changed"
    else:
        save(protocol, manifest)
    pending = [(case, seed, arm, args.out / "runs" / arm / f"{case['id']}_s{seed}.json")
               for case in cases for seed in case["seeds"] for arm in ARMS]
    if args.reuse_controls:
        for case, seed, arm, dest in pending:
            source = args.reuse_controls / dest.relative_to(args.out)
            if arm == "pose_order_deferred" or dest.exists() or not source.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            for artifact in source.parent.glob(f"{source.stem}*"):
                if artifact != source:
                    copy2(artifact, dest.parent / artifact.name)
            copy2(source, dest)
    pending = [(case, seed, arm, dest) for case, seed, arm, dest in pending if not dest.exists()]
    if not pending:
        return
    model, tokenizer = load_base_model("4b", as_float32=False)
    proposer = make_model_proposer(model, tokenizer, compute_logps=True)
    rescue = CatalogueRescue()
    for case, seed, arm, dest in pending:
        graph, row = run_case(case, seed, arm, proposer, profile, rescue, fingerprint)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if graph is not None:
            dest.with_suffix(".ldr").write_text(bricknet.graph_to_ldr(graph))
            mesh = triangles(graph)
            for view, angle in enumerate((28, 118, 210)):
                render_view(mesh, radians(angle), 320).save(dest.with_name(f"{dest.stem}_view{view}.png"))
        save(dest, row)
        print(arm, case["id"], row["parts"], row["exact_wheel_layout"], row["strict_vehicle_release"],
              {k: row["cost"][k] for k in ("draws", "placements", "checks", "geometry_calls")},
              f"{row['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

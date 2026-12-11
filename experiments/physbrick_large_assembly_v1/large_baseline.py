"""Paired original-caption generation with the same frozen model and policy."""
import bricknet
import numpy as np

from controller import generate
from generate import policy_for
from joint_coverage import JointMenus
from large import HERE, OUT, SEEDS, freeze, hashes, verify_hashes
from opportunity import CueMatcher
from procedure_model import part, steps
from relations import matches, support_relation
from stage12_run import LIMITS, certify, evaluate
from stage22b_common import load_merged_model
from visual_scores import MODELS
from week2 import PROFILES, TABLE, read, require_reference
from week3_common import MANIFEST, MIXED, NARROW, SCORER_MODELS, catalogue_arm, pinned_policies

ARMS = ("legacy_12", "scaled")


def limits(band, arm):
    multiplier = 1 if arm == "legacy_12" else {"13-24": 2, "25-48": 4}[band]
    return {k: v * multiplier for k, v in LIMITS.items()}


def recount(row, cap):
    tested, solved, draws, geometry, calls = 0, 0, 0, 0, 0

    def add(step, *, prepared=False):
        nonlocal tested, solved, geometry
        if "geometry" in step and not step.get("reused_check"):
            tested += int(not prepared or row.get("separate_screening", False))
            geometry += int(not prepared)
            solved += "load" in step

    for menu in row["menus"]:
        if menu["mode"] == "proposal_batch":
            draws += len(menu["draws"])
            calls += 1
        elif menu["mode"] == "native_first":
            for step in menu["attempts"]:
                add(step, prepared=step.get("source") == "catalogue_rescue")
        elif menu["mode"] == "root_frame":
            add(menu["root"])
            for step in menu["attempts"]:
                add(step)
        geometry += menu.get("screened", 0)
        if not row.get("separate_screening", False):
            tested += menu.get("screened", 0)
    installed = []
    for event in row["trace"]:
        for step in event["steps"]:
            add(step)
        if event["committed"]:
            installed.extend(event["actions"])
    assert "".join(installed) == row["program"] and len(installed) == row["depth"]
    assert (tested, solved, draws, geometry, calls) == tuple(
        row[key] for key in ("placements", "checks", "draws", "geometry_calls", "model_calls"))
    for key, cap_key in (("placements", "placement_limit"), ("checks", "check_limit"), ("draws", "draw_limit"),
                         ("geometry_calls", "geometry_limit"), ("depth", "depth_limit"), ("seconds", "seconds")):
        assert 0 <= row[key] <= cap[cap_key] and np.isfinite(row[key]), (key, row[key], cap[cap_key])


def caption_request(case):
    rules = case["explicit_caption"]
    parsed = support_relation(case["caption"])
    # The support extractor checks the observed native direct parent only for a
    # single explicitly recognized endpoint of each phrase in the source CAD.
    record = read(OUT / "qualification" / f"{case['family']}.json")
    placed = [" | ".join(part(action)) for action in steps(record["program"])]
    if parsed:
        load = [i for i, name in enumerate(placed) if matches(parsed["load"], name)]
        host = [i for i, name in enumerate(placed) if matches(parsed["support"], name)]
        if len(load) == len(host) == 1 and load[0] != host[0]:
            graph = bricknet.parse_ldr(record["cad"])
            pair = {load[0], host[0]}
            if any({int(e["a"]), int(e["b"])} == pair for e in graph.edges):
                return {**rules, "support": parsed, "relation_status": "check_direct_connector"}
    return {**rules, "support": None, "relation_status": "ungradable"}


def matched(request, program):
    actions = list(steps(program))
    declarations = [part(action) for action in actions]
    matched_flags = [any(CueMatcher.matches(cue, item) for item in declarations) for cue in request["cues"]]
    support = request["support"]
    observed = None
    if support:
        tree = bricknet.parse_sample(program).tree if program else None
        names = [" | ".join(item) for item in declarations]
        observed = bool(tree and any(
            matches(support["load"], names[e.child]) and matches(support["support"], names[e.parent])
            or matches(support["load"], names[e.parent]) and matches(support["support"], names[e.child])
            for e in tree.edges))
    return dict(total=len(matched_flags), matched=sum(matched_flags),
                missing=[cue for cue, present in zip(request["cues"], matched_flags, strict=True) if not present],
                observed_support=observed)


def run():
    source = OUT / "from_empty_panels.json"
    verify_hashes(read(OUT / "donor_registration.json")["input_sha256"])
    panels = read(source)
    specimen = catalogue_arm(NARROW, MIXED)
    adapter, adapter_hash = pinned_policies()[MIXED]
    paths = [TABLE, PROFILES, adapter / "adapter_model.safetensors", adapter / "adapter_config.json"]
    verify_hashes({str(p): MANIFEST[str(p)] for p in paths})
    reference = require_reference()
    assert {k: list(v) for k, v in MODELS.items()} == SCORER_MODELS
    code = hashes([HERE / "large_baseline.py", HERE / "large.py", HERE / "run.sh",
                   "experiments/physbrick_week3/week3_common.py",
                   "experiments/briconstrain_20261207/visual_inputs.py",
                   "experiments/briconstrain_20261207/visual_scores.py",
                   "experiments/briconstrain_20261207/relations.py",
                   "experiments/physbrick_week1/stage12_run.py", source, *paths])
    roots = {}
    for band, panel in panels.items():
        root = OUT / "from_empty" / band
        roots[band] = root
        freeze(root / "dev_cohort.json", panel)
        freeze(root / "caption_requests.json", {r["family"]: caption_request(r) for r in panel["cases"]})
        freeze(root / "registration.json", dict(band=band, reference=reference, seeds=SEEDS,
              limits={arm: limits(band, arm) for arm in ARMS}, inputs_sha256=code, scorers=MODELS,
              model=MIXED, adapter=adapter_hash, policy=NARROW, source_roles="TRAIN receiver only",
              widths=[specimen.root_width, specimen.width], original_caption_only=True))
    if not any(panel["cases"] for panel in panels.values()):
        print("No replayable original-caption receivers in the frozen roster.", flush=True)
        return
    table, pairs = read(TABLE), JointMenus(read(PROFILES)).get
    model = tokenizer = None
    for arm in ARMS:
        for band, root in roots.items():
            cap = limits(band, arm)
            requests = read(root / "caption_requests.json")
            panel = panels[band]["cases"]
            for i, case in enumerate(panel, 1):
                for seed in SEEDS:
                    path = root / "memory_pilot" / arm / str(seed) / f"{case['id']}.json"
                    meta = dict(arm=arm, family=case["family"], caption=case["caption"], seed=seed,
                                adapter=adapter_hash, mechanics_online=True, queue_limit=specimen.width,
                                root_queue_limit=specimen.root_width, native_first=True, root_select=True)
                    if path.is_file():
                        row = read(path)
                        assert all(row[k] == v for k, v in meta.items())
                        recount(row, cap)
                        assert path.with_suffix(".ldr").exists() == bool(row["depth"])
                        continue
                    if model is None:
                        model, tokenizer = load_merged_model(reference, adapter)
                    draft, menu, pending = policy_for(model, tokenizer, specimen.mode, table, {}, seed,
                                                      pair_menu=pairs, native_first=True)
                    state, row = generate(case["caption"], draft, policy=menu, seed=seed, mechanics=True,
                                          root_select=True, pending_requirement=pending, queue_limit=specimen.width,
                                          root_queue_limit=specimen.root_width, record_draws=True, full_slates=True, **cap)
                    row.update(meta)
                    row["caption_cue_result"] = matched(requests[case["family"]], row["program"])
                    recount(row, cap)
                    certify(path, state, row, True)
                    print("baseline", band, arm, i, len(panel), seed, row["depth"], row["stop"], flush=True)
    del model, tokenizer
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    for band, root in roots.items():
        if panels[band]["cases"]:
            evaluate(root, set(ARMS))
            print("baseline visuals saved", band, flush=True)
        else:
            freeze(root / "no_replayable_reference.json", dict(band=band, enrolled=0, reason="no replayable captioned receivers"))

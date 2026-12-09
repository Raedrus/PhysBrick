"""Attribute data coverage and audit canonical cycles and equal-density CoG sensitivity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import bricknet
from bricknet.graph import _FIXED_ORIENTED, _FAM_NAMES, _part_info
import numpy as np

from attachments import FAMILY_FILE, REG, exclusions, graphs, pose_command
from checked_io import save
from controller import Assembly, realize
from e2brick_plus.articulated_physics import check_articulated_realization
from e2brick_plus.future_mechanics import evaluate
from e2brick_plus.thesis_physics import ROOT, thesis_profile


def read(path):
    return json.loads(path.read_text())


def corpus(base, out):
    all_rows = list(map(json.loads, FAMILY_FILE.open()))
    excluded, _ = exclusions()
    selection = read(base / "attachment_split.json")
    fit = {r["group_id"] for r in selection["fit"]}
    examples = read(base / "training_examples.json")["examples"]
    windows = Counter(r["family"] for r in examples)
    labels = read(base.parent / "product_transfer/classified.json")
    totals = defaultdict(Counter)
    flags = []
    fixed = list(_FAM_NAMES).index("fixed")
    with np.load(REG / "derived_graphs.npz") as archive:
        arrays = {k: archive[k] for k in archive.files}
    for row in all_rows:
        family = row["group_id"]
        if family in excluded:
            continue
        i = row["graph_index"]
        n = int(np.diff(arrays["node_ptr"][i:i+2])[0])
        category = labels.get(family, {}).get("domain", "unclassified")
        stratum = f"{row['development_split']}/{category}/{n}"
        tally = totals[stratum]
        tally["registered_sources"] += 1
        e = slice(*arrays["edge_ptr"][i:i+2])
        has_fixed = fixed in arrays["edge_kind"][e]
        if not (has_fixed or family in fit or family in windows):
            continue
        _, graph = next(graphs([row], arrays))
        if family in windows:
            tally["checked_source_rows"] += 1
            tally["paired_caption_windows"] += windows[family]
        if family in fit:
            tally["attachment_fit_sources"] += 1
            for edge in graph.edges:
                for direction in (True, False):
                    result = pose_command(graph, edge, direction)
                    name = edge["family"] + ("/exact" if result else "/roundtrip_failed")
                    tally[name] += 1
        ambiguous = [j for j,e in enumerate(graph.edges) if e["family"] == "fixed" and
                     _part_info(graph.part_ids[int(e["a"])]).conns[int(e["a_conn"])][1] not in _FIXED_ORIENTED]
        if ambiguous:
            matrices = np.asarray(bricknet.decode_graph(graph))
            check = check_articulated_realization(graph, matrices)
            flags.append(dict(family=family, source=row["source_id"], split=row["development_split"],
                              ambiguous_edges=ambiguous, canonical_residual=check.status,
                              violations=check.details["violations"]))
    save(out/"source_audit.json", dict(strata=totals, flagged=flags, protected_excluded=len(excluded),
         classification="Existing product-transfer labels. Unclassified sources retain their own stratum.",
         audit="Position-only constraint for ambiguous fixed orientations, full residual for other edges.",
         status=Counter(r["canonical_residual"] for r in flags)))


def sensitivity(out):
    standard = thesis_profile()
    configured = read(ROOT / "data/physical_properties/bricknet_training_cog_v3/equal_density_checker_profile.json")
    scenario = dict(standard, allow_equal_density_assemblies=configured["allow_equal_density_assemblies"])
    transitions, details = Counter(), {}
    for path in sorted((out/"field_runs").glob("*/*/*.json")):
        r = read(path)
        start = Assembly()
        frames = np.eye(3)
        records = []
        for branch in r["trace"]:
            temp = start
            for step in branch["steps"]:
                if "load" not in step:
                    break
                temp, why = realize(temp, step["action"], frames)
                if temp is None:
                    raise ValueError((path, why))
                original = step["load"]
                second = evaluate(temp.graph, ROOT/"data/resources", scenario)
                transitions[original["status"]+"/"+second["status"]] += 1
                if original["status"] != second["status"] or original["status"] == "UNKNOWN":
                    records.append(dict(prefix=temp.text, nominal=original["reason"],
                        nominal_status=original["status"], alternate=second["status"], reason=second["reason"]))
            if branch["committed"]:
                start = temp
        assert start.text == r["program"]
        details[str(path.relative_to(out))] = records
    save(out/"cog_sensitivity.json", dict(transitions=transitions, details=details,
         profile_change="Allow equal-density CoG for eligible multi-component moulds; retain the nominal masses and capacities."))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("corpus", "sensitivity"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.stage == "corpus":
        corpus(args.base, args.out)
    else:
        sensitivity(args.out)

"""Audit pilot families against same-inventory registered sources."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from attachments import FAMILY_FILE, REG, exclusions, graphs
from checked_io import save
from qualify import identity
from world import realize_graph


def connectivity(graph):
    nodes = list(zip(graph.part_ids, graph.colors))
    return Counter(
        (str(edge["family"]), tuple(sorted(
            (int(nodes[int(edge[node])][0]), int(nodes[int(edge[node])][1]), int(edge[node+"_conn"]))
            for node in ("a", "b"))))
        for edge in graph.edges
    )


def run(out, cohort="dev_cohort.json"):
    schedule = json.loads((out / cohort).read_text())
    all_rows = list(map(json.loads, FAMILY_FILE.open()))
    registered = {r["group_id"]: r for r in all_rows}
    protected, _ = exclusions()
    enrolled = {case["family"] for case in schedule["cases"]}
    assert not enrolled & protected
    with np.load(REG / "derived_graphs.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}

    def inventory(row):
        graph = row["graph_index"]
        block = slice(*arrays["node_ptr"][graph:graph+2])
        return tuple(sorted(zip(map(int, arrays["part_ids"][block]), map(int, arrays["colors"][block]))))

    targets = {k: inventory(registered[k]) for k in enrolled}
    shelf = defaultdict(list)
    for row in all_rows:
        key = inventory(row)
        if key in targets.values() and row["group_id"] not in protected:
            shelf[key].append(row)
    counts, matches, unresolved = Counter(), [], []
    for row, source in graphs((registered[key] for key in sorted(enrolled)), arrays):
        family = row["group_id"]
        signature = connectivity(source)
        for other, candidate in graphs(shelf[targets[family]], arrays):
            if other["group_id"] == family:
                continue
            counts["same_coloured_inventory"] += 1
            counts[other["development_split"] + "_candidates"] += 1
            if signature != connectivity(candidate):
                counts["different_colour_port_connectivity"] += 1
                continue
            _, reference = realize_graph(candidate)
            _, primary = realize_graph(source)
            if reference is None or primary is None:
                unresolved.append([family, other["group_id"]])
                continue
            other_poses = replace(candidate, transforms=reference)
            source_poses = replace(source, transforms=primary)
            if identity(source, other_poses) is not None and identity(candidate, source_poses) is not None:
                matches.append([family, other["group_id"], other["development_split"]])
    save(out / "family_dedup_audit.json", dict(
        development_families=len(enrolled), protected_excluded=len(protected), counts=counts,
        rigid_matches=matches, unresolved=unresolved, transform_tolerance=1e-5,
        rules="Same coloured mould multiset and colour-port connectivity, then rigid pose alignment and mutual connector identity"))
    print(counts, "rigid_matches", len(matches), "unresolved", len(unresolved), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)

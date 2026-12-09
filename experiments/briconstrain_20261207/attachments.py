"""Build and evaluate a directed part-pair table using the native BrickNet grammar."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from time import monotonic

import bricknet
from bricknet.core import Part, Tree
from bricknet.graph import _edge_matrix, _graph_from_arrays, _make_tree_edge, _part_info
from bricknet.tree import serialize_tree
import numpy as np

from checked_io import save
from execute_plan import native_edges
from prepare_stage15 import InventoryIndex

BASE = Path("outputs/thesis_physics")
REG = Path("data/manifests/sft_registration")
FAMILY_FILE = REG / "source_groups.jsonl"
GEOMETRY_LIMIT = 1024


def key(parent, child):
    return f"{parent}/{child}"


@lru_cache(maxsize=4096)
def catalogue(parent, child):
    commands = (
        command for host_port in _part_info(parent).conns for child_port in _part_info(child).conns
        for command in native_edges(host_port, child_port)
    )
    return tuple(islice(commands, GEOMETRY_LIMIT + 1))


def pose_command(graph, edge, forward):
    a, b = int(edge["a"]), int(edge["b"])
    p, c = (a, b) if forward else (b, a)
    host, part = graph.part_ids[p], graph.part_ids[c]
    pose = _edge_matrix(edge, graph.part_ids[a], graph.part_ids[b])
    if not forward:
        pose = np.linalg.inv(pose)
    try:
        mate = _make_tree_edge(edge, 0, 1, forward, graph.part_ids)
        tree = Tree((Part(host, 15), Part(part, 15)), (mate,))
        lines = serialize_tree(tree).splitlines()
        text = "\n".join(lines) + "\n"
        parsed = bricknet.parse_sample(text)
        if parsed.error:
            return None
        built = np.asarray(bricknet.decode_graph(bricknet.tree_to_graph(parsed.tree))[1])
    except (ValueError, KeyError, IndexError):
        return None
    if np.max(abs(built - pose)) > 1e-5:
        return None
    return key(host, part), lines[2].split(" ", 1)[1]


def exclusions():
    ledger = json.loads((BASE / "product_transfer/repeat_enrollment.json").read_text())["ledger"]
    protected = set(ledger["protected_sink_families"])
    assert len(protected) == 23
    return protected, set(ledger["exposed_families"])


def digest(value):
    return sha256(value.encode()).hexdigest()


def graphs(rows, arrays):
    for row in rows:
        i = row["graph_index"]
        node = slice(*arrays["node_ptr"][i:i + 2])
        e = slice(*arrays["edge_ptr"][i:i + 2])
        parts, colors = (arrays[k][node] for k in ("part_ids", "colors"))
        yield row, _graph_from_arrays(
            parts, colors, *(arrays[k][e] for k in ("edge_kind", "edge_idx", "edge_yaw", "edge_flip", "edge_rot")), None
        )


def split(out, *, fit_count, holdout_count):
    protected, exposed = exclusions()
    rows = list(map(json.loads, FAMILY_FILE.open()))
    with np.load(REG / "derived_graphs.npz") as data:
        parts = data["part_ids"]
        ptr = data["node_ptr"]
    def inventory(row):
        return parts[slice(*ptr[row["graph_index"]:row["graph_index"] + 2])]
    unused = [r for r in rows if r["development_split"] == "TRAIN"
              and r["group_id"] not in protected | exposed and 3 <= len(inventory(r)) <= 24]
    unused.sort(key=lambda r: digest("attachment-v1/" + r["group_id"]))
    forbidden = InventoryIndex(inventory(r) for r in rows if r["group_id"] in protected)
    chosen = set()
    holdout = []
    for row in unused:
        if row["group_id"] in chosen or forbidden.near(inventory(row)):
            continue
        chosen.add(row["group_id"])
        holdout.append(row)
        forbidden.add(inventory(row))
        if len(holdout) == holdout_count:
            break
    fit = []
    for row in unused:
        if row["group_id"] in chosen or forbidden.near(inventory(row)):
            continue
        chosen.add(row["group_id"])
        fit.append(row)
        if len(fit) == fit_count:
            break
    if len(holdout) != holdout_count or len(fit) != fit_count:
        raise RuntimeError(f"insufficient clean families: fit={len(fit)}, holdout={len(holdout)}")
    save(out / "attachment_split.json", dict(fit=fit, holdout=holdout,
        protected_count=len(protected), excluded_exposed=len(exposed), inventory_jaccard_threshold=.8))
    print(f"Sealed {len(fit)} TRAIN fit and {len(holdout)} held-out TRAIN families.", flush=True)


def read_edges(graph):
    for edge in graph.edges:
        family = str(edge["family"])
        for forward in (True, False):
            yield family, pose_command(graph, edge, forward)


def run(out):
    manifest = json.loads((out / "attachment_split.json").read_text())
    with np.load(REG / "derived_graphs.npz") as data:
        arrays = {k: data[k] for k in data.files}
    observations = defaultdict(Counter)
    rejected = Counter()
    started = monotonic()
    for _, graph in graphs(manifest["fit"], arrays):
        for family, result in read_edges(graph):
            if result is None:
                rejected[family] += 1
            else:
                pair, cmd = result
                observations[pair][cmd] += 1
    table = {pair: [cmd for cmd, _ in sorted(tallies.items(), key=lambda kv: (-kv[1], kv[0]))]
             for pair, tallies in observations.items()}
    fit_seconds = monotonic() - started
    save(out / "attachment_table.json", table)
    tally = defaultdict(Counter)
    per_pair = {}
    for _, graph in graphs(manifest["holdout"], arrays):
        for family, result in read_edges(graph):
            rows = tally[family]
            rows["all"] += 1
            if result is None:
                rows["native_roundtrip_failed"] += 1
                continue
            pair, command = result
            if pair not in per_pair:
                host, child = map(int, pair.split("/"))
                candidates = catalogue(host, child)
                per_pair[pair] = (len(candidates) > GEOMETRY_LIMIT, set(candidates[:GEOMETRY_LIMIT]))
            truncated, enumeration = per_pair[pair]
            seen = pair in table
            enum_hit, observed_hit = command in enumeration, command in observations.get(pair, {})
            rows["native_roundtrip_pass"] += 1
            rows["seen_pair" if seen else "unseen_pair"] += 1
            rows["catalogue_truncated"] += truncated
            rows["enumerated_hit"] += enum_hit
            rows["observed_hit"] += observed_hit
            rows["union_hit"] += enum_hit or observed_hit
            rows["seen_pair_union_hit" if seen else "unseen_pair_union_hit"] += enum_hit or observed_hit
    save(out / "attachment_coverage.json", dict(fit=len(manifest["fit"]), holdout=len(manifest["holdout"]),
        fit_seconds=fit_seconds, elapsed_seconds=monotonic() - started, table_pairs=len(table),
        table_bytes=(out / "attachment_table.json").stat().st_size, per_pair_limit=GEOMETRY_LIMIT,
        rejected_observations=rejected, by_family=tally))
    print(json.dumps(tally), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("split", "coverage"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--fit", type=int, default=768)
    parser.add_argument("--holdout", type=int, default=96)
    args = parser.parse_args()
    if args.stage == "split":
        if (args.out / "attachment_split.json").exists():
            raise FileExistsError("Enrollment already exists")
        split(args.out, fit_count=args.fit, holdout_count=args.holdout)
    else:
        run(args.out)

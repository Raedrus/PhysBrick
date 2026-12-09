"""Add TRAIN pose templates transferable across compatible ports and audit exact coverage."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
import json
from pathlib import Path

from bricknet.graph import _part_info
import numpy as np

from attachments import REG, catalogue, graphs, key, pose_command
from checked_io import save
from decoding import interleave
from execute_plan import native_edges


def signature(tokens):
    if tokens[0] in {"stud", "axle"}:
        return " ".join((tokens[0], tokens[1], tokens[3]))
    return " ".join(tokens[:3])


class JointMenus:
    def __init__(self, profiles):
        self.legacy = "schema" not in profiles
        if not self.legacy and profiles["schema"] != "connector_subtype_v2":
            raise ValueError("Unknown joint profile release")
        self.profiles = profiles if self.legacy else profiles["profiles"]

    def templates(self, tokens):
        group = signature(tokens)
        start = 5
        if self.legacy and tokens[0] in {"stud", "axle"}:
            # Frozen December 7 archives used child port label here, and
            # carried flip from the receiving template. Reproduce those runs.
            group = " ".join((tokens[0], tokens[1], tokens[4]))
            start = 6
        return (" ".join(tokens[:start] + fields.split()) for fields in self.profiles.get(group, ()))

    @lru_cache(maxsize=4096)
    def get(self, parent, child):
        by_family = defaultdict(dict)
        for port in _part_info(parent).conns:
            for other in _part_info(child).conns:
                lines = native_edges(port, other)
                first = next(lines, None)
                if first is None:
                    continue
                tokens = first.split()
                family = tokens[0]
                # Baseline states stay first per engagement. Empirical poses are
                # limited per subtype, and realization still checks each offered pose.
                by_family[family].setdefault(first, (first, *self.templates(tokens), *lines))
        groups = [interleave(list(ports.values())) for _, ports in sorted(by_family.items())]
        return tuple(islice(dict.fromkeys(interleave(groups)), 1024))


def run(base, out):
    split = json.loads((base / "attachment_split.json").read_text())
    observed = json.loads((base / "attachment_table.json").read_text())
    frequency = defaultdict(Counter)
    for commands in observed.values():
        for line in commands:
            tokens = line.split()
            if tokens[0] in {"axle", "ball", "hinge"}:
                frequency[signature(tokens)][" ".join(tokens[5:])] += 1
    profiles = {k: [p for p, _ in c.most_common(12)] for k, c in frequency.items()}
    profiles = dict(schema="connector_subtype_v2", profiles=profiles)
    revised = JointMenus(profiles)
    counts = defaultdict(Counter)
    menus = {}

    with np.load(REG / "derived_graphs.npz") as payload:
        arrays = {k: payload[k] for k in payload.files}
    for _, graph in graphs(split["holdout"], arrays):
        for edge in graph.edges:
            family = str(edge["family"])
            row = counts[family]
            for forward in (True, False):
                row["all"] += 1
                match = pose_command(graph, edge, forward)
                if match is None:
                    row["unrepresentable_at_1e5"] += 1
                    continue
                pair, action = match
                if pair not in menus:
                    hosts = tuple(map(int, pair.split("/")))
                    learned = set(observed.get(pair, ()))
                    original = set(catalogue(*hosts)[:1024])
                    improved = set(revised.get(*hosts))
                    menus[pair] = original, improved, learned
                original, improved, learned = menus[pair]
                row["original_union"] += action in original or action in learned
                row["revised_union"] += action in improved or action in learned
                row["gained"] += action in improved and action not in (original | learned)
                row["lost"] += action in original and action not in (improved | learned)
    save(out / "joint_profiles.json", profiles)
    save(out / "joint_coverage.json", dict(counts=counts, catalogue_cap=1024, fit_families=len(split["fit"]),
         holdout_families=len(split["holdout"]), comparison="Previously diagnosed held-out TRAIN panel"))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.base, args.out)

"""Print aggregate Option A capacity without selecting or writing a cohort."""
import json
import lzma
import re
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from attachments import BASE, FAMILY_FILE, REG, exclusions, graphs
from dedup_audit import connectivity
from enroll import DOMAINS
from prepare_stage15 import InventoryIndex
from qualify import identity
from world import realize_graph


def read(path):
    return json.loads(path.read_text())


def current_exposures(registered, initial):
    ids = set(initial)
    ledger = re.compile("schedule|enroll|quer|bank|fresh|famil|expos|cohort|cases|donor|reserve|registry|split|protect|seal|train|reference", re.I)
    token = re.compile(rb'"([0-9a-f]{64})"')
    for path in BASE.rglob("*.json"):
        if ledger.search(path.name) and path.stat().st_size <= 45_000_000:
            ids.update(key for raw in token.findall(path.read_bytes()) if (key := raw.decode()) in registered)
    return ids


def standard_parts():
    base = Path("data/physical_properties")
    masses = read(base / "catalog_masses_v2.json")["parts"]
    with (base / "bricknet_training_cog_v3/parts.jsonl").open() as stream:
        return {p["bricknet_part_id"] for p in map(json.loads, stream)
                if p["status"] not in {"REVIEW", "CAD_ASSEMBLY_EQUAL_DENSITY"}
                and float(masses.get(p["ldraw_id"], {}).get("mass_g") or 0) > 0
                and (Path("data/resources/cvx") / (p["ldraw_id"] + ".cvx.obj")).is_file()}


def tagged_families(candidates, rows):
    sources = {rows[g]["raw_source_id"]: g for g in candidates}
    patterns = [*DOMAINS.values(), re.compile(
        r"\b(tool|machine|device|appliance|mechanism|instrument|camera|lamp|switch|lever|crane)\b", re.I)]
    tagged = set()
    with lzma.open("data/raw/bricknet_release/captions_sft.jsonl.xz", "rt") as stream:
        for row in map(json.loads, stream):
            group = sources.pop(row["id"], None)
            if group is not None and any(p.search(row["caption"].split(".")[0]) for p in patterns):
                tagged.add(group)
    return tagged


def maximum_size(candidates, inventory):
    multisets = [Counter(map(int, inventory(g))) for g in sorted(candidates)]
    n = len(multisets)
    conflicts = []
    for i, j in combinations(range(n), 2):
        a, b = multisets[i], multisets[j]
        intersection = (a & b).total()
        if 5 * intersection >= 4 * (a.total() + b.total() - intersection):
            conflicts.append((i, j))
    if not conflicts:
        return n
    m = len(conflicts)
    matrix = coo_matrix((np.ones(2*m), (np.repeat(np.arange(m), 2),
                        np.ravel(conflicts))), shape=(m, n)).tocsc()
    result = milp(-np.ones(n), integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, 0, 1), options={"mip_rel_gap": 0})
    assert result.success and result.mip_gap == 0
    return round(-result.fun)


def main():
    with FAMILY_FILE.open() as stream:
        rows = {r["group_id"]: r for r in map(json.loads, stream)}
    with np.load(REG / "derived_graphs.npz") as data:
        arrays = {k: data[k] for k in data.files}
    ptr = arrays["node_ptr"]
    parts = arrays["part_ids"]
    colors = arrays["colors"]
    supported = np.isin(parts, list(standard_parts()))

    def block(g):
        i = rows[g]["graph_index"]
        return slice(ptr[i], ptr[i+1])

    def inventory(g):
        return parts[block(g)]

    def colored(g):
        s = block(g)
        return tuple(sorted(zip(map(int, parts[s]), map(int, colors[s]))))

    protected, exposed = exclusions()
    excluded = current_exposures(rows, protected | exposed)
    pool = {g for g, r in rows.items() if r["development_split"] == "DEV"
            and 3 <= len(inventory(g)) <= 12 and supported[block(g)].all()}
    fresh = pool - excluded
    base = BASE / "briconstrain_20261207"
    used = {r["group_id"] for r in read(base / "attachment_split.json")["fit"]}
    used.update(r["family"] for r in read(base / "training_examples.json")["examples"])
    used.update(r["family"] for r in read(BASE / "step2_memory_20261208/bank.json")["single"])
    near = InventoryIndex(inventory(g) for g in used | protected)
    candidates = {g for g in fresh if not near.near(inventory(g))}
    tagged = tagged_families(candidates, rows)
    print("Full-property / after exact exclusions / after fitted TRAIN and protected inventories:",
          len(pool), len(fresh), len(candidates))

    shelf = defaultdict(list)
    for g in candidates:
        shelf[colored(g)].append(g)

    @lru_cache(maxsize=1024)
    def graph(g):
        return next(graphs([rows[g]], arrays))[1]

    @lru_cache(maxsize=1024)
    def posed(g):
        obj = graph(g)
        _, mats = realize_graph(obj)
        return None if mats is None else replace(obj, transforms=mats)

    matches, unresolved = defaultdict(set), defaultdict(set)
    for g, r in rows.items():
        if g in protected or not 3 <= len(inventory(g)) <= 12:
            continue
        split = r["development_split"]
        for h in shelf.get(colored(g), ()):
            if g == h or h in matches[split] or connectivity(graph(g)) != connectivity(graph(h)):
                continue
            trained, candidate = posed(g), posed(h)
            if trained is None or candidate is None:
                unresolved[split].add(h)
            elif identity(graph(h), trained) is not None and identity(graph(g), candidate) is not None:
                matches[split].add(h)

    def report(label, groups):
        print(label, "candidates", len(groups), "maximum", maximum_size(groups, inventory),
              "tagged candidates", len(groups & tagged), "tagged maximum", maximum_size(groups & tagged, inventory))

    report("Before rigid audit", candidates)
    for splits in (("TRAIN",), ("TRAIN", "DEV")):
        duplicate = set().union(*(matches[s] for s in splits))
        pending = set().union(*(unresolved[s] for s in splits)) - duplicate
        print(splits, "confirmed matches", len(duplicate), "unresolved only", len(pending))
        report("After rigid audit", candidates - duplicate - pending)


if __name__ == "__main__":
    main()

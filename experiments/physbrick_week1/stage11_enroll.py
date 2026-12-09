"""Jointly allocate the Week 1 cohorts before any decoder run."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
import json
import lzma
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from attachments import BASE, FAMILY_FILE, REG, digest, exclusions, graphs
from checked_io import save
import dedup_audit
from enroll import DOMAINS
from prepare_stage15 import InventoryIndex
from qualify import identity
from world import realize_graph

sys.path.append(str(BASE / "physbrick_week1_review_20261208"))
from check_capacity import current_exposures, standard_parts

OUT = BASE / "physbrick_week1_20261208"
ORIGINAL = BASE / "briconstrain_20261207"
DOMAINS = dict(DOMAINS, tool_or_device=re.compile(
    r"\b(tool|machine|device|appliance|mechanism|instrument|camera|lamp|switch|lever|crane)\b", re.I))


def read(path):
    return json.loads(path.read_text())


class Registry:
    def __init__(self):
        with FAMILY_FILE.open() as stream:
            self.rows = {r["group_id"]: r for r in map(json.loads, stream)}
        with np.load(REG / "derived_graphs.npz") as data:
            self.arrays = {k: data[k] for k in data.files}
        self.supported = np.isin(self.arrays["part_ids"], list(standard_parts()))

    def block(self, family):
        i = self.rows[family]["graph_index"]
        return slice(*self.arrays["node_ptr"][i:i + 2])

    def inventory(self, family):
        return self.arrays["part_ids"][self.block(family)]

    def colored(self, family):
        block = self.block(family)
        return tuple(sorted(zip(map(int, self.arrays["part_ids"][block]),
                                map(int, self.arrays["colors"][block]))))

    def full(self, family):
        block = self.block(family)
        return 3 <= block.stop - block.start <= 12 and self.supported[block].all()


def rigid_exclusions(registry, candidates, protected):
    shelf = defaultdict(list)
    for family in sorted(candidates):
        shelf[registry.colored(family)].append(family)

    @lru_cache(maxsize=1024)
    def graph(family):
        return next(graphs([registry.rows[family]], registry.arrays))[1]

    @lru_cache(maxsize=1024)
    def posed(family):
        source = graph(family)
        _, matrices = realize_graph(source)
        return None if matrices is None else replace(source, transforms=matrices)

    matches, unresolved = defaultdict(set), defaultdict(set)
    for family, row in registry.rows.items():
        if family in protected or not 3 <= len(registry.inventory(family)) <= 12:
            continue
        split = row["development_split"]
        for candidate in shelf.get(registry.colored(family), ()):
            if family == candidate or candidate in matches[split]:
                continue
            if dedup_audit.connectivity(graph(family)) != dedup_audit.connectivity(graph(candidate)):
                continue
            left, right = posed(family), posed(candidate)
            if left is None or right is None:
                unresolved[split].add(candidate)
            elif identity(graph(candidate), left) is not None and identity(graph(family), right) is not None:
                matches[split].add(candidate)
    return matches, unresolved


def conflict(a, b):
    intersection = (a & b).total()
    return 5 * intersection >= 4 * (a.total() + b.total() - intersection)


def maximum_selection(registry, candidates):
    ordered = sorted(candidates, key=lambda g: digest("physbrick-w1-v1/" + g))
    inventories = [Counter(map(int, registry.inventory(g))) for g in ordered]
    size = len(ordered)
    edges = [(i, j) for i, j in combinations(range(size), 2) if conflict(inventories[i], inventories[j])]
    matrix = coo_matrix((np.ones(2 * len(edges)),
                         (np.repeat(np.arange(len(edges)), 2), np.asarray(edges, dtype=int).ravel())),
                        shape=(len(edges), size)).tocsc()
    weights = 1.0 + 1e-6 * np.arange(1, size + 1)
    result = milp(-weights, integrality=np.ones(size), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, 0, 1), options={"mip_rel_gap": 0})
    if not result.success or result.mip_gap != 0:
        raise RuntimeError(f"Enrollment MILP did not close at zero gap: {result.message}")
    selected = [g for g, take in zip(ordered, result.x, strict=True) if take > .5]
    assert all(not conflict(inventories[i], inventories[j])
               for i, j in combinations(np.flatnonzero(result.x > .5), 2))
    return selected, dict(mip_gap=result.mip_gap, conflicts=len(edges), objective=-result.fun)


def captions_for(registry, families):
    sources = {registry.rows[g]["raw_source_id"]: g for g in families}
    result = {}
    with lzma.open("data/raw/bricknet_release/captions_sft.jsonl.xz", "rt") as stream:
        for row in map(json.loads, stream):
            if row["id"] in sources:
                result.setdefault(sources[row["id"]], row["caption"])
    assert set(result) == set(families) and all(result.values())
    return result


def split_cohorts(registry, selected):
    captions = captions_for(registry, selected)
    strata = defaultdict(list)
    for family in sorted(selected, key=lambda g: digest("physbrick-w1-split/" + g)):
        caption = captions[family]
        domain = next((d for d, pattern in DOMAINS.items() if pattern.search(caption.split(".")[0])), "other")
        parts = len(registry.inventory(family))
        band = "3-5" if parts <= 5 else "6-8" if parts <= 8 else "9-12"
        strata[domain, band].append(dict(family=family, caption=caption, domain=domain, size_band=band,
                                       source=registry.rows[family]["raw_source_id"]))
    # Largest remainder gives integer per-stratum shares and an exact global DEV count.
    shares = {key: divmod(50 * len(rows), len(selected)) for key, rows in strata.items()}
    allocations = {key: whole for key, (whole, _) in shares.items()}
    for key in sorted(shares, key=lambda k: (-shares[k][1], k))[:50 - sum(allocations.values())]:
        allocations[key] += 1
    dev, confirmation = [], []
    for key, rows in sorted(strata.items()):
        split = allocations[key]
        dev.extend(rows[:split])
        confirmation.extend(rows[split:])
    for prefix, cases in (("P", dev), ("C", confirmation)):
        for i, case in enumerate(cases, 1):
            case["id"] = f"{prefix}{i:02}"
    return dev, confirmation, {" / ".join(k): dict(total=len(strata[k]), dev=allocations[k])
                               for k in sorted(strata)}


def main():
    out = OUT / "cohort"
    if out.exists():
        raise FileExistsError(out)
    registry = Registry()
    protected, exposed = exclusions()
    excluded = current_exposures(registry.rows, protected | exposed)
    pool = {g for g, row in registry.rows.items() if row["development_split"] == "DEV" and registry.full(g)}
    used = {r["group_id"] for r in read(ORIGINAL / "attachment_split.json")["fit"]}
    used.update(r["family"] for r in read(ORIGINAL / "training_examples.json")["examples"])
    used.update(r["family"] for r in read(BASE / "step2_memory_20261208/bank.json")["single"])
    fresh = pool - excluded
    counts = dict(full_property=len(pool), exact=len(fresh))

    def require(stage, expected):
        print(stage, counts[stage], flush=True)
        if counts[stage] != expected:
            out.mkdir(parents=True, exist_ok=False)
            save(out / "enrollment_audit.json", dict(counts=counts, stopped_at=stage, expected=expected))
            raise SystemExit(f"Enrollment stopped at {stage}: expected {expected}, observed {counts[stage]}")
    require("exact", 309)
    near = InventoryIndex(registry.inventory(g) for g in used | protected)
    candidates = {g for g in fresh if not near.near(registry.inventory(g))}
    counts["inventory"] = len(candidates)
    require("inventory", 273)
    matches, unresolved = rigid_exclusions(registry, candidates, protected)
    rigid_bad = set().union(matches["TRAIN"], matches["DEV"])
    rigid_unknown = set().union(unresolved["TRAIN"], unresolved["DEV"]) - rigid_bad
    clean = candidates - rigid_bad - rigid_unknown
    counts["rigid"] = len(clean)
    require("rigid", 205)
    selected, solver = maximum_selection(registry, clean)
    counts["selected"] = len(selected)
    require("selected", 144)
    dev, confirmation, strata = split_cohorts(registry, selected)
    d, c = ({r["family"] for r in cases} for cases in (dev, confirmation))
    assert len(d) == 50 and len(c) == 94 and not d & c and not (d | c) & excluded
    out.mkdir(parents=True, exist_ok=False)
    save(out / "dev_cohort.json", dict(cases=dev))
    dedup_audit.run(out)
    verification = read(out / "family_dedup_audit.json")
    assert not verification["rigid_matches"] and not verification["unresolved"]
    save(out / "train_exclusion_inputs.json", dict(
        family_ids=sorted(d | c), inventories=[registry.inventory(g).tolist() for g in sorted(d | c)]))
    sealed = out / "confirmation_cohort_SEALED.json"
    save(sealed, dict(cases=confirmation, generation_authorized=False))
    sealed.chmod(0o400)
    precision = 1.96 / (2 * np.sqrt(len(c) + 1.96**2))
    save(out / "enrollment_audit.json", dict(counts=counts, dev=len(d), confirmation=len(c),
         protected=len(protected), exposed_exact=len(excluded), fitted_sources=len(used),
         rigid_matches=len(rigid_bad), rigid_unresolved=len(rigid_unknown), solver=solver, strata=strata,
         confirmation_worst_case_wilson_95_half_width=precision,
         confirmation_use="Frozen; no Week 1 generation or scoring",
         training_exclusion_inputs="Family IDs and inventories only; no captions or reference placements"))
    (out / "REPORT.md").write_text(
        f"# Stage 1.1 · Frozen cohort enrollment\n\nEnrolled {len(d)} DEV and sealed {len(c)} confirmation "
        f"families. Across both cohorts all inventory similarities are below 0.8. The independent DEV "
        "audit found zero rigid matches and zero unresolved comparisons.\n\n"
        f"At {len(c)} independent families, the maximum 95% Wilson half-width for a binary family outcome "
        f"is {precision:.1%}. Precision for paired effects depends on the observed family-level differences.\n")
    print(f"Frozen {len(d)} DEV and {len(c)} confirmation families", flush=True)


if __name__ == "__main__":
    main()

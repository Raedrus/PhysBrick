"""Larger-assembly TRAIN pilot, with separate frozen inputs and saved stages."""
import argparse
import hashlib
import json
import lzma
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import bricknet
from bricknet.graph import _component_adjacency, sample_tree
from bricknet.tree import serialize_tree
import numpy as np

from attachments import FAMILY_FILE, REG, graphs
from checked_io import save
from controlled import IDENTITY, digest, geometry_status
from controller import Assembly, Ledger, check_step
from e2brick_plus.backend import realize_graph
from procedure_model import part, steps
from stage11_enroll import DOMAINS, Registry
from week2 import EXCLUSION, FIT_SOURCE, PROFILES, TABLE, fingerprint, read


HERE = Path(__file__).resolve().parent
OUT = Path("outputs/thesis_physics/physbrick_large_assembly_v1")
PLAN = Path("docs/progress/2026-12-09-physbrick-larger-assemblies-plan.md")
CAPTIONS = Path("data/raw/bricknet_release/captions_sft.jsonl.xz")
SALT = "physbrick-large-assembly-v1/"
# low, high, role capacity, prefix min, prefix max, control capacity, baseline capacity
BANDS = {"13-24": (13, 24, 160, 6, 12, 48, 24), "25-48": (25, 48, 80, 12, 20, 24, 12)}
EXPECTED = {"13-24": {"train": 11406, "supported": 2400}, "25-48": {"train": 11393, "supported": 1250}}
ROLES = tuple("ABCD")
SEEDS = (0, 1)
SOURCE_TIMEOUT = 120
REGISTRY = None
HISTORY = OUT.parent


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        assert digest(read(path)) == digest(data), f"Frozen artifact differs: {path}"
    else:
        save(path, data)


def hashes(paths):
    return {str(p): fingerprint(Path(p)) for p in paths}


def verify_hashes(mapping):
    assert hashes(mapping) == mapping, "A registered input changed"


def order(family):
    return hashlib.sha256((SALT + family).encode()).hexdigest()


def band_for(size):
    return next((band for band, (lo, hi, *_) in BANDS.items() if lo <= size <= hi), None)


def inventory(reg, family):
    return tuple(map(int, reg.inventory(family)))


def census(reg):
    groups = {b: [] for b in BANDS}
    summary = {b: dict(train=0, supported=0) for b in BANDS}
    for family, row in reg.rows.items():
        if row["development_split"] != "TRAIN":
            continue
        block = reg.block(family)
        band = band_for(block.stop - block.start)
        if band is None:
            continue
        summary[band]["train"] += 1
        if reg.supported[block].all():
            summary[band]["supported"] += 1
            groups[band].append(family)
    freeze(OUT / "census.json", dict(counts=summary, expected=EXPECTED, input_sha256=hashes([
        FAMILY_FILE, REG / "derived_graphs.npz", "data/physical_properties/catalog_masses_v2.json",
        "data/physical_properties/bricknet_training_cog_v3/parts.jsonl",
    ])))
    print("census", summary, flush=True)
    assert summary == EXPECTED, "Resolve the census discrepancy before sampling"
    return groups


class InventoryConflicts:
    """Use integer multiset Jaccard and overlapping mould postings."""
    def __init__(self):
        self.postings = defaultdict(list)
        self.sizes = {}

    def add(self, key, items):
        self.sizes[key] = len(items)
        for item, count in Counter(items).items():
            self.postings[item].append((key, count))

    def matches(self, items):
        size = len(items)
        overlap = Counter()
        for part_id, count in Counter(items).items():
            for key, other_count in self.postings[part_id]:
                n = self.sizes[key]
                if 4 * size <= 5 * n and 4 * n <= 5 * size:
                    overlap[key] += min(count, other_count)
        return {k for k, total in overlap.items() if 9 * total >= 4 * (size + self.sizes[k])}


def previous(reg):
    """Use archived enrollment or receiver identities outside Week 3."""
    product = HISTORY / "product_transfer/repeat_enrollment.json"
    refit = HISTORY / "experience_refit/split.json"
    width = HISTORY / "physbrick_startup_width_20261209/stage_reserve/reserve_cohort.json"
    old = HISTORY / "physbrick_consequence_v1/motif_recipient_replay.jsonl"
    older_control = HISTORY / "physbrick_consequence_v1/inclusion.json"
    published = read(EXCLUSION)
    ledger = read(product)["ledger"]
    pools = {
        str(EXCLUSION): set(published["family_ids"]),
        str(product): set(ledger["protected_sink_families"]) | set(ledger["exposed_families"]),
        str(refit): set(read(refit)["excluded_sink_families"]),
        str(width): {r["family"] for r in read(width)["cases"]},
    }
    # Extract complete registered family IDs only. Source fit is tracked separately.
    for path in (old, older_control):
        import re
        pools[str(path)] = {x.decode() for x in re.findall(rb'"([0-9a-f]{64})"', path.read_bytes())
                            if x.decode() in reg.rows}
    assert len(published["family_ids"]) == 144
    blocked = set().union(*pools.values())
    index = InventoryConflicts()
    for family in sorted(blocked & reg.rows.keys()):
        index.add(family, inventory(reg, family))
    for i, items in enumerate(published["inventories"]):
        index.add(f"published_inventory/{i}", items)
    return blocked, index, {p: len(ids) for p, ids in pools.items()}


def captions(reg, families):
    wanted = {reg.rows[g]["raw_source_id"]: g for g in families}
    result = {}
    with lzma.open(CAPTIONS, "rt") as stream:
        for row in map(json.loads, stream):
            family = wanted.pop(row["id"], None)
            if family is not None:
                result[family] = row["caption"]
                if not wanted:
                    break
    return result


def enrollment(reg):
    supported = census(reg)
    blocked, exclusions, provenance = previous(reg)
    eligible, removed = [], {}
    index, by_family = InventoryConflicts(), {}
    parent, conflicts = {}, 0

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for band, groups in supported.items():
        for family in sorted(groups, key=order):
            inv = inventory(reg, family)
            near = exclusions.matches(inv)
            reason = "historical_identity" if family in blocked else "protected_inventory" if near else None
            if reason:
                removed[family] = dict(band=band, reason=reason, conflicts=sorted(near))
                continue
            eligible.append(family)
            by_family[family] = band
            parent[family] = family
            neighbors = index.matches(inv)
            for other in neighbors:
                parent[root(other)] = root(family)
            conflicts += len(neighbors)
            index.add(family, inv)
    components = defaultdict(list)
    for family in eligible:
        components[root(family)].append(family)
    groups = sorted((sorted(g, key=order) for g in components.values()), key=lambda g: order(g[0]))
    slots = {b: {"donor": [], "receiver": []} for b in BANDS}
    component_rows = []
    for i, group in enumerate(groups):
        role = ("donor", "receiver")[i % 2]
        component_rows.append(dict(group=group, role=role))
        for family in group:
            slots[by_family[family]][role].append(family)
    for band, roles in slots.items():
        for role, families in roles.items():
            roles[role] = sorted(families, key=order)[:BANDS[band][2]]
    selected = [f for roles in slots.values() for families in roles.values() for f in families]
    text = captions(reg, selected)
    fit = set(read(FIT_SOURCE)["fit_families"])
    old_fit = HISTORY / "briconstrain_20261207/attachment_split.json"
    old_att = {r["group_id"] for r in read(old_fit)["fit"]}
    roster = {}
    for band, roles in slots.items():
        for role, families in roles.items():
            for family in families:
                caption = text.get(family, "")
                row = reg.rows[family]
                domain = next((d for d, pat in DOMAINS.items() if pat.search(caption.split(".")[0])), "other")
                roster[family] = dict(family=family, band=band, role=role, size=len(inventory(reg, family)),
                                      source=row["raw_source_id"], caption=caption, domain=domain,
                                      expanded_attachment_fit=family in fit, earlier_attachment_fit=family in old_att)
    freeze(OUT / "enrollment.json", dict(
        version=SALT, registration_code_sha256=fingerprint(HERE / "large.py"),
        input_sha256=hashes([PLAN, CAPTIONS, FIT_SOURCE, old_fit, *provenance]),
        census_sha256=fingerprint(OUT / "census.json"), protected_input_counts=provenance,
        duplicate_rule="Exact/rigid duplicates share their mould multisets and are covered by the inventory edges.",
        groups=component_rows, conflicts=conflicts, excluded=removed, slots=slots, roster=roster,
        shortfalls={b: {r: BANDS[b][2] - len(f) for r, f in roles.items()} for b, roles in slots.items()},
        base_model_exposure="Registered TRAIN. Family-level membership of the frozen base weights is unverified."))
    print("enrolled", {b: {r: len(f) for r, f in roles.items()} for b, roles in slots.items()},
          "excluded", len(removed), "components", len(groups), "conflicts", conflicts, flush=True)


def enrollment_checked():
    reg = read(OUT / "enrollment.json")
    assert reg["registration_code_sha256"] == fingerprint(HERE / "large.py")
    assert reg["census_sha256"] == fingerprint(OUT / "census.json")
    return reg


def bfs_order(graph, root):
    _, neighbors = _component_adjacency(graph, 0)
    queue, visited = [root], {root}
    for node in queue:
        for other, _, _ in neighbors.get(node, []):
            if other not in visited:
                queue.append(other)
                visited.add(other)
    return queue


def edge_set(graph, remap=None):
    remap = list(range(len(graph.part_ids))) if remap is None else remap
    return {(str(e["family"]), tuple(sorted((remap[int(e[s])], int(e[s + "_conn"])) for s in ("a", "b"))))
            for e in graph.edges}


def public_window(family, band, program):
    tree = bricknet.parse_sample(program).tree
    actions = list(steps(program))
    lo, hi = BANDS[band][3:5]
    choices = []
    for depth in range(lo, min(hi, len(actions) - 4) + 1):
        parents = [tree.edges[i - 1].parent for i in range(depth, depth + 4)]
        if (parents[0] < depth and parents[1] == depth and parents[2] in (depth, depth + 1)
                and depth <= parents[3] <= depth + 2):
            choices.append((abs(2 * depth - lo - hi), depth, parents))
    if not choices:
        return None, None
    _, depth, parents = min(choices)
    witness = actions[depth:depth + 4]
    goals = {}
    for i, (role, action) in enumerate(zip(ROLES, witness, strict=True)):
        mould, colour = part(action)
        goals[role] = dict(mould=mould, colour=colour)
        if i:
            goals[role].update(parent=ROLES[parents[i] - depth], joint=action.splitlines()[1].split()[1])
    prefix = "".join(actions[:depth])
    public = dict(family_id=family, case_id=digest([SALT, family, depth, IDENTITY]), band=band,
                  prefix=prefix, depth=depth, frame=IDENTITY, goals=goals,
                  prefix_hash=digest(prefix), goal_hash=digest(goals), frame_hash=digest(IDENTITY))
    return public, witness


def qualify(meta):
    started = monotonic()
    family = meta["family"]
    _, graph = next(graphs([REGISTRY.rows[family]], REGISTRY.arrays))
    degree = Counter(int(e[s]) for e in graph.edges for s in ("a", "b"))
    result = meta | dict(components=len(graph.components), branching=sum(d >= 3 for d in degree.values()),
                         source_joints=Counter(str(e["family"]) for e in graph.edges), roots=[], status="DISCONNECTED")
    if len(graph.components) != 1:
        return result | dict(seconds=monotonic() - started)
    pose, authored = realize_graph(graph)
    if authored is None:
        return result | dict(status="INCOMPLETE_SOURCE", reason=pose.reason, seconds=monotonic() - started)
    deadline = started + SOURCE_TIMEOUT
    programs = set()
    result["duplicate_programs"] = 0
    result["status"] = "NO_PASSING_ROOT"
    for root in sorted(graph.components[0]):
        if len(result["roots"]) == 8 or monotonic() >= deadline:
            break
        try:
            program = serialize_tree(sample_tree(graph, method="bfs", seed=root))
        except (ValueError, KeyError, IndexError) as err:
            result["roots"].append(dict(root=int(root), status="INCOMPLETE_SOURCE", reason=str(err)))
            continue
        if program in programs:
            result["duplicate_programs"] += 1
            continue
        programs.add(program)
        attempt = dict(root=int(root), program_hash=digest(program), status="INCOMPLETE_SOURCE")
        result["roots"].append(attempt)
        parsed = bricknet.parse_sample(program)
        nodes = bfs_order(graph, root)
        if parsed.error or len(parsed.tree.parts) != len(nodes) or len(nodes) != meta["size"]:
            attempt["reason"] = "serialization_part_count_or_parse"
            continue
        remap = {source: i for i, source in enumerate(nodes)}
        decoded = bricknet.tree_to_graph(parsed.tree)
        _, poses = realize_graph(decoded)
        if (tuple(graph.part_ids[i] for i in nodes) != tuple(decoded.part_ids)
                or tuple(graph.colors[i] for i in nodes) != tuple(decoded.colors) or poses is None):
            attempt["reason"] = "serialization_part_identity"
            continue
        relative = np.linalg.inv(authored[root]) @ authored[nodes]
        error = float(np.max(np.abs(poses - relative)))
        attempt["max_pose_error_ldu_or_rotation_coefficient"] = error
        if error > 1e-6:
            attempt["reason"] = "serialization_relative_pose"
            continue
        mandatory = edge_set(graph, remap)
        intended = bricknet.parse_ldr(bricknet.graph_to_ldr(
            type(decoded)(decoded.part_ids, decoded.colors, poses, decoded.edges, decoded.components)))
        if not mandatory <= edge_set(intended):
            attempt["reason"] = "serialization_mandatory_connector_loss"
            continue
        state, receipts = Assembly(), []
        ledger = Ledger(deadline, depth_limit=48)
        for action in steps(program):
            if monotonic() >= deadline:
                state = None
                attempt.update(status="TIMEOUT", reason="source_wall_limit")
                break
            state, event = check_step(state, action, np.asarray(IDENTITY), ledger)
            receipts.append(event)
            if state is None:
                load = event.get("load", {})
                attempt.update(status=load.get("status", geometry_status(event["geometry"])),
                               reason=load.get("reason", event["geometry"]), failure_receipt=event)
                break
        attempt["depth_checked"] = len(receipts)
        attempt["prefix_load_hashes"] = [r["load"]["input_sha256"] for r in receipts if "load" in r]
        if state is None:
            continue
        assert state.depth == meta["size"]
        if not mandatory <= edge_set(state.graph):
            attempt["reason"] = "replayed_mandatory_connector_loss"
            continue
        assert all(r["accepted"] and r["load"]["status"] == "PASS" for r in receipts)
        attempt.update(status="PASS", reason="full_nominal_replay")
        public, witness = public_window(family, meta["band"], program)
        result.update(status="PASS", root=int(root), program=program, receipts=receipts,
                      public=public, witness=witness, mandatory_edges=len(mandatory),
                      cad=bricknet.graph_to_ldr(state.graph))
        break
    if result["status"] != "PASS":
        statuses = {a["status"] for a in result["roots"]}
        if monotonic() >= deadline or "TIMEOUT" in statuses:
            result["status"] = "TIMEOUT"
        elif "UNKNOWN" in statuses:
            result["status"] = "UNKNOWN"
        elif statuses == {"INCOMPLETE_SOURCE"}:
            result["status"] = "INCOMPLETE_SOURCE"
    return result | dict(seconds=monotonic() - started)


def qualify_job(meta):
    path = OUT / "qualification" / f"{meta['family']}.json"
    if path.is_file():
        row = read(path)
        assert all(row[k] == v for k, v in meta.items())
        return row
    row = qualify(meta)
    save(path, row)
    return row


def qualify_batch(metas, workers):
    (OUT / "qualification").mkdir(exist_ok=True)
    if workers == 1:
        yield from map(qualify_job, metas)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            yield from pool.map(qualify_job, metas, chunksize=1)


def main():
    global REGISTRY
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("census", "enroll", "smoke-donors", "qualify", "smoke", "donors",
                                          "controlled", "baseline", "verify"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage in ("census", "enroll", "smoke-donors", "qualify"):
        REGISTRY = Registry()
    if args.stage == "census":
        census(REGISTRY)
    elif args.stage == "enroll":
        enrollment(REGISTRY)
    elif args.stage in ("smoke-donors", "qualify"):
        reg = enrollment_checked()
        verify_hashes(reg["input_sha256"])
        verify_hashes(read(OUT / "census.json")["input_sha256"])
        if args.stage == "smoke-donors":
            families = reg["slots"]["13-24"]["donor"][:3] + reg["slots"]["25-48"]["donor"][:2]
        else:
            assert read(OUT / "smoke.json")["status"] == "PASS"
            families = list(reg["roster"])
        rows = []
        for i, row in enumerate(qualify_batch([reg["roster"][g] for g in families], args.workers), 1):
            rows.append(row)
            print(i, len(families), row["band"], row["role"], row["family"][:12], row["status"],
                  bool(row.get("public")), round(row["seconds"], 3), flush=True)
        if args.stage == "smoke-donors":
            freeze(OUT / "smoke_donors.json", dict(families=families, results=[
                {k: row[k] for k in ("family", "band", "size", "status", "seconds", "roots")} for row in rows]))
    elif args.stage in ("smoke", "donors", "controlled"):
        from large_control import run
        run(args.stage, args.workers)
    elif args.stage == "baseline":
        from large_baseline import run
        run()
    else:
        from large_report import run
        run()


if __name__ == "__main__":
    # Importing stage helpers shares constants without initializing a second registry.
    import sys
    sys.modules["large"] = sys.modules[__name__]
    main()

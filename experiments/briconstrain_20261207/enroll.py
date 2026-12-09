"""Seal fresh original-caption development inputs before opening generator outputs."""
from argparse import ArgumentParser
from collections import Counter
import json
import lzma
from pathlib import Path
import re

import numpy as np

from attachments import BASE, FAMILY_FILE, REG, digest, exclusions
from checked_io import save
from prepare_stage15 import InventoryIndex

DOMAINS = {
    "vehicle": re.compile(r"\b(vehicle|car|truck|tractor|motorcycle|cart|wagon|train|locomotive|aircraft|airplane|plane|helicopter|boat|ship|submarine|spacecraft|spaceship|rocket|tanker)\b", re.I),
    "building_or_furniture": re.compile(r"\b(bench|chair|table|stool|bed|desk|sofa|cabinet|shelf|stand|building|house|tower|wall|gate|structure|arch|fountain|platform|stairs|fence|castle|bridge)\b", re.I),
    "figure_or_nature": re.compile(r"\b(figure|humanoid|robot|creature|animal|tree|plant|flower|horse|bird|dog|cat|bear|dinosaur|snake|fish|dragon|sculpture|character)\b", re.I),
}


def enroll(out, *, followup=False, confirmation_size=None):
    size = confirmation_size if confirmation_size is not None else 24
    if size < 1:
        raise ValueError("Enrollment size must be positive")
    dest = out / ("confirmation_cohort.json" if confirmation_size is not None else "dev_cohort.json")
    if dest.exists():
        raise FileExistsError(dest)
    rows = list(map(json.loads, FAMILY_FILE.open()))
    known = {r["group_id"]: r for r in rows}
    protected, exposed = exclusions()
    excluded = protected | exposed
    # Include later experiment exposure ledgers that postdate the archived index.
    matcher = re.compile("schedule|enroll|quer|bank|fresh|famil|expos|cohort|cases|donor|reserve|registry|split|protect|seal|train|reference", re.I)
    token = re.compile(rb'"([0-9a-f]{64})"')
    for path in BASE.rglob("*.json"):
        if matcher.search(path.name) and path.stat().st_size <= 45_000_000:
            excluded.update(v for raw in token.findall(path.read_bytes()) if (v := raw.decode()) in known)
    data = np.load(REG / "derived_graphs.npz")
    ptr, parts = data["node_ptr"], data["part_ids"]
    def inventory(row):
        i = row["graph_index"]
        return parts[ptr[i]:ptr[i + 1]]
    near = InventoryIndex(inventory(known[g]) for g in excluded if g in known)
    eligible = {r["raw_source_id"]: r for r in rows if r["development_split"] == "DEV"
                and r["group_id"] not in excluded and 3 <= len(inventory(r)) <= 12}
    captions = {}
    with lzma.open("data/raw/bricknet_release/captions_sft.jsonl.xz", "rt") as stream:
        for row in map(json.loads, stream):
            if row["id"] in eligible:
                captions.setdefault(row["id"], row["caption"])
    cases = []
    counts = Counter()
    pool = []
    version = "briconstrain-dev-v2/" if followup else "briconstrain-dev-v1/"
    if confirmation_size is not None:
        version = "briconstrain-confirmation-v1/"
    domains = dict(DOMAINS)
    if followup:
        domains["tool_or_device"] = re.compile(
            r"\b(tool|machine|device|appliance|mechanism|instrument|camera|lamp|switch|lever|crane)\b", re.I)
    for source, row in sorted(eligible.items(), key=lambda item: digest(version + item[1]["group_id"])):
        caption = captions.get(source, "")
        domain = next((name for name, pattern in domains.items() if pattern.search(caption.split(".")[0])), None)
        if domain is not None:
            pool.append((source, row, caption, domain))
    if confirmation_size is not None:
        edge_ptr, edge_kinds = data["edge_ptr"], data["edge_kind"]

    def strata(row):
        i = row["graph_index"]
        n = len(inventory(row))
        joint_ids = edge_kinds[edge_ptr[i]:edge_ptr[i+1]]
        from bricknet.graph import _FAM_NAMES
        return ("3-5" if n<=5 else "6-8" if n<=8 else "9-12",
                tuple(sorted({_FAM_NAMES[int(j)] for j in joint_ids})))
    if confirmation_size is not None:
        # Interleave the prehashed pools by product, size and joint mix before applying quotas.
        depths = Counter()
        interleaved = []
        for item in pool:
            key = (item[3], *strata(item[1]))
            interleaved.append((depths[key], item))
            depths[key] += 1
        pool = [item for _, item in sorted(interleaved, key=lambda pair: pair[0])]
    chosen = set()
    caps = (8,12) if followup else (8,)
    if confirmation_size is not None:
        caps = ((size + len(domains)-1)//len(domains), (size+1)//2)
    for cap in caps:
        for source, row, caption, domain in pool:
            if len(cases) == size:
                break
            if source in chosen or counts[domain] >= cap or near.near(inventory(row)):
                continue
            chosen.add(source)
            counts[domain] += 1
            cases.append(dict(id=f"D{len(cases) + 1:02}", caption=caption, family=row["group_id"],
                              domain=domain, source=source))
            if confirmation_size is not None:
                band, joints = strata(row)
                cases[-1].update(size_band=band, reference_joint_families=joints)
            near.add(inventory(row))
    if len(cases) != size:
        raise RuntimeError(f"Partial enrollment {counts}")
    save(dest, dict(cases=cases, counts=counts, protected_count=len(protected), excluded=len(excluded),
                    inventory_jaccard_threshold=.8, arms_receive=["caption"]))
    print(counts, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    enroll(args.out, followup=args.followup)

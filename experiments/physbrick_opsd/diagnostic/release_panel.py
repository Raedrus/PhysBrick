"""Freeze release-aware TRAIN and DEV families without opening sealed evaluation data."""

import argparse
import hashlib
import json
import lzma
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from e2brick_plus.dataset import sha256
from e2brick_plus.opsd.cohorts import CAPTIONS_SFT_XZ, DERIVED_NPZ, FAMILY_FILE, _InventoryFilter, supported_part_ids_v3
from experiments.physbrick_opsd.diagnostic.release_native import write_json


CATEGORIES = {
    "bus": r"\b(?:bus|school bus|minibus|double.decker)\b",
    "aircraft": r"\b(?:aircraft|airplane|plane|jet|helicopter|biplane)\b",
    "car": r"\b(?:car|racecar|buggy|coupe|sedan|roadster)\b",
    "furniture": r"\b(?:chair|armchair|stool|desk|table|sofa|couch|bed|bench)\b",
}
SIZE_BANDS = {"small": (3, 12), "medium": (13, 48), "detailed": (49, 120)}
TRAIN_COUNTS = {"small": 7, "detailed": 3, "medium": 6}
DEV_COUNTS = {"medium": 2, "detailed": 1}


def exposure_inventory(root, registered):
    pattern = re.compile(rb'"([0-9a-f]{64})"')
    exposed = set()
    paths = []
    for path in root.rglob("*.json"):
        if "sealed" in path.name.lower() or "release_aware" in str(path) or path.stat().st_size > 45_000_000:
            continue
        if not re.search(r"enroll|cohort|schedule|sample|case|bank|expos|panel|register|ref|round_.*caption|exclusion", path.name, re.I):
            continue
        ids = {match.decode() for match in pattern.findall(path.read_bytes())} & registered
        if ids:
            paths.append(str(path))
            exposed.update(ids)
    return exposed, paths


def nominal_caption(lines):
    candidate = sorted(lines, key=lambda text: (len(text), text))
    for text in candidate:
        lead = re.split(r"[.!?\n]", text, maxsplit=1)[0]
        categories = [label for label, reg in CATEGORIES.items() if re.search(reg, lead, flags=re.I)]
        if len(categories) == 1 and 36 <= len(text) <= 600:
            return categories[0], text
    return None, None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("protocol", type=Path)
    args = cli.parse_args()
    out = args.protocol.parent / "panel.json"
    if out.exists():
        raise FileExistsError(out)
    source = json.loads(args.protocol.read_text())
    rows = list(map(json.loads, FAMILY_FILE.open()))
    valid_families = {r["group_id"] for r in rows}
    exposed, ledger_paths = exposure_inventory(Path("outputs/thesis_physics"), valid_families)
    exposed.update(case["family_id"] for case in source["cases"] if case["family_id"])
    with np.load(DERIVED_NPZ, allow_pickle=False) as graphs:
        ptr, pids = graphs["node_ptr"], graphs["part_ids"]
    with lzma.open(CAPTIONS_SFT_XZ, "rt", encoding="utf-8") as stream:
        captions = list(map(json.loads, stream))
    supported = supported_part_ids_v3()
    pool = defaultdict(list)
    exposed_inventories = []
    for row in rows:
        idx = row["graph_index"]
        part_ids = pids[ptr[idx]:ptr[idx+1]].tolist()
        count = len(part_ids)
        family, split = row["group_id"], row["development_split"]
        if family in exposed:
            exposed_inventories.append(part_ids)
            continue
        band = next((name for name, (lo, hi) in SIZE_BANDS.items() if lo <= count <= hi), None)
        if not band or (split == "DEV" and band == "small") or not set(part_ids) <= supported:
            continue
        variants = [captions[k] for k in row["caption_rows"]]
        assert all(v["id"] == row["raw_source_id"] for v in variants)
        category, caption = nominal_caption([v["caption"] for v in variants])
        if category:
            candidate = {"family": family, "source_id": row["raw_source_id"], "graph_index": idx,
                         "graph_sha256": row["graph_sha256"], "category": category, "size_band": band,
                         "reference_parts": count, "caption": caption, "split": split,
                         "caption_row": next(k for k in row["caption_rows"] if captions[k]["caption"] == caption),
                         "exposure": "No identity match in inspected public experiment ledgers. BrickNet pretraining exposure is unverified."}
            pool[split, category, band].append((candidate, part_ids))
    historical = _InventoryFilter(exposed_inventories)
    chosen = {"TRAIN": [], "DEV": []}
    selected_families, inventories = set(), []
    counts = {}
    for split, strata in (("DEV", DEV_COUNTS), ("TRAIN", TRAIN_COUNTS)):
        for category in CATEGORIES:
            unfilled = 0
            for band, nominal_target in strata.items():
                target = nominal_target + (unfilled if split == "TRAIN" and band == "medium" else 0)
                key = (split, category, band)
                ordered = sorted(pool[key], key=lambda pair: hashlib.sha256(
                    ("release-aware-20261211-v1/" + pair[0]["family"]).encode()).hexdigest())
                count = 0
                for row, ids in ordered:
                    if count >= target:
                        break
                    inv = Counter(ids)
                    if row["family"] in selected_families or historical.near(ids):
                        continue
                    if any(5 * (inv & prev).total() >= 4 * (inv | prev).total() for prev in inventories):
                        continue
                    chosen[split].append(row)
                    selected_families.add(row["family"])
                    inventories.append(inv)
                    count += 1
                unfilled += max(0, nominal_target - count)
                counts["/".join(key)] = {"target": target, "nominal_target": nominal_target,
                                        "eligible_before_duplicate_filter": len(ordered), "selected": count}
    # Round-robin categories and give the first tranche one small and one medium case per class.
    first = []
    for band in ("small", "medium"):
        for category in CATEGORIES:
            row = next((r for r in chosen["TRAIN"] if r["size_band"] == band and r["category"] == category), None)
            if row:
                first.append(row)
    assert len(first) == 8, counts
    scheduled = {row["family"] for row in first}
    trailing = []
    for category in CATEGORIES:
        candidates = [r for r in chosen["TRAIN"] if r["category"] == category and r["family"] not in scheduled]
        trailing.append(candidates)
    train = first + [group[i] for i in range(max(map(len, trailing))) for group in trailing if i < len(group)]
    write_json(out, {"version": 1, "train": train, "dev": chosen["DEV"], "first_tranche": 8,
                     "counts": counts, "sealed_scope": "DEV references exceed the sealed registered range of 3–12 parts.",
                     "historical_exposure_ledger_paths": ledger_paths, "historical_registered_families": len(exposed),
                     "inventory_near_duplicate_threshold": .8,
                     "input_hashes": {str(p): sha256(p) for p in (FAMILY_FILE, DERIVED_NPZ, CAPTIONS_SFT_XZ)}})
    print(f"Selected {len(train)} TRAIN and {len(chosen['DEV'])} DEV families", flush=True)
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()

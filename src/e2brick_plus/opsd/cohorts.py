"""Cohort enrollment (>=320 sealed test cohort, TRAIN round schedules, category pilot)."""
from __future__ import annotations

import hashlib
import io
import json
import lzma
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..mass_properties import load_mass_registry, load_part_centres
from ..physics_bricknet import SUPPORTED_CENTRES

REG_DIR = Path("data/manifests/sft_registration")
FAMILY_FILE = REG_DIR / "source_groups.jsonl"
DERIVED_NPZ = REG_DIR / "derived_graphs.npz"
CAPTIONS_SFT_XZ = Path("data/raw/bricknet_release/captions_sft.jsonl.xz")
BRICKNET_RELEASE_ZIP = Path("bricknet-release.zip")
EXCLUSION_BASE = Path("outputs/thesis_physics")
MASS_V3_PATH = Path("data/physical_properties/catalog_masses_v3.json")
COG_V3_PATH = Path("data/physical_properties/bricknet_training_cog_v3/bricknet_cog.npz")
WEEK1_EXCLUSION_FILE = Path("outputs/thesis_physics/physbrick_week1_20261208/cohort/train_exclusion_inputs.json")
FIT_AUDIT_FILE = Path("outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/fit_audit.json")
REPEAT_ENROLL_FILE = Path("outputs/thesis_physics/product_transfer/repeat_enrollment.json")

DOMAINS: dict[str, re.Pattern[str]] = {
    "vehicle": re.compile(r"\b(car|truck|van|bus|train|plane|aircraft|airplane|jet|helicopter|ship|boat|yacht|bike|motorcycle|spacecraft|spaceship|rocket|rover|tank|tractor|excavator|cart|wagon|buggy)\b", re.I),
    "building_or_furniture": re.compile(r"\b(house|building|tower|castle|bridge|wall|gate|door|arch|chair|table|desk|bed|sofa|couch|bench|cabinet|shelf|lamp|lantern|stand|pedestal|fountain|gazebo|shed|barn|shop|store|cafe)\b", re.I),
    "figure_or_nature": re.compile(r"\b(minifig|figure|person|robot|mech|dragon|dinosaur|animal|dog|cat|bird|fish|horse|tree|plant|flower|bush|cactus|mushroom|rock|mountain|forest|garden)\b", re.I),
    "tool_or_device": re.compile(r"\b(tool|machine|device|appliance|mechanism|instrument|camera|lamp|switch|lever|crane|microscope|telescope|printer|pump|engine|motor|generator|radar|satellite)\b", re.I),
}

PILOT_CATEGORIES: dict[str, re.Pattern[str]] = {
    "plane": re.compile(r"\b(plane|airplane|aircraft|jet)\b", re.I),
    "car": re.compile(r"\b(car|sedan|coupe|racecar|buggy)\b", re.I),
    "bus": re.compile(r"\b(bus|coach|minibus)\b", re.I),
    "table": re.compile(r"\b(table|desk)\b", re.I),
    "chair": re.compile(r"\b(chair|armchair|stool)\b", re.I),
    "house": re.compile(r"\b(house|cottage|cabin)\b", re.I),
    "robot": re.compile(r"\b(robot|mech|android)\b", re.I),
    "lamp": re.compile(r"\b(lamp|lantern|streetlight)\b", re.I),
    "tree": re.compile(r"\b(tree|pine|palm|oak)\b", re.I),
    "ship": re.compile(r"\b(ship|boat|vessel|yacht|sailboat)\b", re.I),
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def supported_part_ids_v3(
    *,
    mass_path: Path = MASS_V3_PATH,
    cog_path: Path = COG_V3_PATH,
    cvx_dir: Path = Path("data/resources/cvx"),
) -> set[int]:
    """Part IDs with verified v3 mass, accepted cog_v3 centre, and convex collider."""
    masses = load_mass_registry(str(mass_path.resolve()))
    stems, _, statuses, _ = load_part_centres(str(cog_path.resolve()))
    return {
        i
        for i, status in enumerate(statuses)
        if status in SUPPORTED_CENTRES and stems[i] in masses and (cvx_dir / f"{stems[i]}.cvx.obj").is_file()
    }


def classify_stratum(caption: str, n_parts: int) -> tuple[str, str]:
    first_sentence = caption.split(".")[0]
    domain = next((d for d, pat in DOMAINS.items() if pat.search(first_sentence)), "other")
    band = "3-5" if n_parts <= 5 else "6-8" if n_parts <= 8 else "9-12"
    return domain, band


def _conflict(a: Counter, b: Counter) -> bool:
    inter = (a & b).total()
    return 5 * inter >= 4 * (a.total() + b.total() - inter)


class _InventoryFilter:
    """Fast exact Jaccard >= 0.8 filter against a forbidden set of part multisets."""

    def __init__(self, inventories) -> None:
        self.items: list[tuple[Counter, int]] = []
        for inv in inventories:
            c = Counter(map(int, inv))
            self.items.append((c, c.total()))

    def near(self, inv) -> bool:
        q = Counter(map(int, inv))
        qt = q.total()
        for c, ct in self.items:
            if 5 * min(qt, ct) < 4 * max(qt, ct):
                continue
            inter = (q & c).total()
            if 5 * inter >= 4 * (qt + ct - inter):
                return True
        return False


def _current_exposures(registered_ids: set[str], initial: set[str]) -> set[str]:
    ids = set(initial)
    ledger = re.compile(
        "schedule|enroll|quer|bank|fresh|famil|expos|cohort|cases|donor|reserve|registry|split|protect|seal|train|reference",
        re.I,
    )
    token = re.compile(rb'"([0-9a-f]{64})"')
    for path in EXCLUSION_BASE.rglob("*.json"):
        if ledger.search(path.name) and path.stat().st_size <= 45_000_000:
            ids.update(raw.decode() for raw in token.findall(path.read_bytes()) if raw.decode() in registered_ids)
    return ids


def _maximum_independent_set(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(items, key=lambda x: _digest("physbrick-opsd-test-v1/" + x["family"]))
    inventories = [Counter(map(int, x["inventory"])) for x in ordered]
    n = len(ordered)
    edges = [(i, j) for i, j in combinations(range(n), 2) if _conflict(inventories[i], inventories[j])]
    if not edges:
        return ordered, {"conflicts": 0, "mip_gap": 0.0}
    m = len(edges)
    matrix = coo_matrix(
        (np.ones(2 * m), (np.repeat(np.arange(m), 2), np.asarray(edges, dtype=int).ravel())),
        shape=(m, n),
    ).tocsc()
    weights = 1.0 + 1e-6 * np.arange(1, n + 1)
    res = milp(
        -weights,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, 1),
        options={"mip_rel_gap": 0},
    )
    if not res.success or res.mip_gap != 0:
        raise RuntimeError(f"Cohort MILP failed: {res.message}")
    chosen = [item for item, keep in zip(ordered, res.x, strict=True) if keep > 0.5]
    return chosen, {"conflicts": m, "mip_gap": float(res.mip_gap), "objective": float(-res.fun)}


def enroll_sealed_test_cohort(
    out_dir: Path,
    *,
    target_min: int = 320,
) -> dict[str, Any]:
    """Enroll and chmod 0o400 seal a fresh >=320-family 3-12 part test cohort.

    Combines unexposed DEV families from source_groups.jsonl with untouched
    official BrickNet val.npz.xz families (3-12 supported parts), enforcing
    pairwise inventory Jaccard < 0.8 across the cohort and against protected/TRAIN/Week1-3 families.
    """
    out_dir = Path(out_dir)
    sealed_path = out_dir / "test_cohort_SEALED.json"
    if sealed_path.exists():
        raise FileExistsError(f"Sealed cohort already exists: {sealed_path}")

    supported = supported_part_ids_v3()
    rows = {r["group_id"]: r for r in map(json.loads, FAMILY_FILE.open())}
    with np.load(DERIVED_NPZ) as d:
        ptr, pids = d["node_ptr"], d["part_ids"]

    def inv_of(g: str) -> list[int]:
        i = rows[g]["graph_index"]
        return pids[int(ptr[i]) : int(ptr[i + 1])].tolist()

    repeat_ledger = json.loads(REPEAT_ENROLL_FILE.read_text())["ledger"]
    protected = set(repeat_ledger["protected_sink_families"])
    exposed = set(repeat_ledger["exposed_families"])
    w1_cohorts = set(json.loads(WEEK1_EXCLUSION_FILE.read_text())["family_ids"])
    all_excluded = _current_exposures(set(rows), protected | exposed | w1_cohorts)

    # Forbidden inventories: protected sinks + Week 1-3 cohorts + TRAIN split
    forbidden_invs = [inv_of(g) for g in (protected | w1_cohorts) if g in rows]
    # Also forbid inventories of all TRAIN families so zero near-duplicates leak from TRAIN!
    train_invs = [inv_of(g) for g, r in rows.items() if r["development_split"] == "TRAIN" and 3 <= len(inv_of(g)) <= 12]
    near_forbidden = _InventoryFilter(forbidden_invs)
    near_train = _InventoryFilter(train_invs)

    # 1. Unexposed DEV families (3-12 supported parts)
    dev_candidates: dict[str, dict[str, Any]] = {}
    for g, r in rows.items():
        if r["development_split"] != "DEV" or g in all_excluded:
            continue
        inv = inv_of(g)
        if not (3 <= len(inv) <= 12) or not all(p in supported for p in inv):
            continue
        if near_forbidden.near(inv):
            continue
        dev_candidates[g] = {
            "family": g,
            "source_split": "DEV_UNEXPOSED",
            "source": r["raw_source_id"],
            "inventory": inv,
            "n_parts": len(inv),
        }

    # Fetch captions for DEV candidates
    src_to_fam = {v["source"]: k for k, v in dev_candidates.items()}
    with lzma.open(CAPTIONS_SFT_XZ, "rt") as stream:
        for line in stream:
            obj = json.loads(line)
            fam = src_to_fam.get(obj["id"])
            if fam is not None:
                dev_candidates[fam].setdefault("caption", obj["caption"])

    pool: list[dict[str, Any]] = [v for v in dev_candidates.values() if "caption" in v]

    # 2. Untouched BrickNet validation split (bricknet-release/val.npz.xz)
    if BRICKNET_RELEASE_ZIP.is_file():
        with zipfile.ZipFile(BRICKNET_RELEASE_ZIP) as zf:
            with zf.open("bricknet-release/captions_val.jsonl.xz") as raw_cap:
                with lzma.open(raw_cap, "rt") as f:
                    val_captions = {row["id"]: row["caption"] for row in map(json.loads, f)}
            with zf.open("bricknet-release/val.npz.xz") as raw_npz:
                with lzma.open(raw_npz, "rb") as f:
                    with np.load(io.BytesIO(f.read())) as vd:
                        v_ptr, v_pids = vd["node_ptr"], vd["part_ids"]
                        for idx in range(len(v_ptr) - 1):
                            inv = v_pids[int(v_ptr[idx]) : int(v_ptr[idx + 1])].tolist()
                            if not (3 <= len(inv) <= 12) or not all(p in supported for p in inv):
                                continue
                            if idx not in val_captions:
                                continue
                            if near_forbidden.near(inv) or near_train.near(inv):
                                continue
                            fam_id = f"bricknet_val_{idx:04d}"
                            pool.append({
                                "family": fam_id,
                                "source_split": "BRICKNET_VAL",
                                "source": int(idx),
                                "inventory": inv,
                                "n_parts": len(inv),
                                "caption": val_captions[idx],
                            })

    selected, solver_info = _maximum_independent_set(pool)
    if len(selected) < target_min:
        raise RuntimeError(f"Only {len(selected)} independent families enrolled (target >= {target_min})")

    cases = []
    strata_counts = Counter()
    split_counts = Counter()
    for i, item in enumerate(sorted(selected, key=lambda x: _digest("opsd-order/" + x["family"])), 1):
        domain, band = classify_stratum(item["caption"], item["n_parts"])
        strata_counts[f"{domain} / {band}"] += 1
        split_counts[item["source_split"]] += 1
        cases.append({
            "id": f"T{i:03d}",
            "family": item["family"],
            "caption": item["caption"],
            "domain": domain,
            "size_band": band,
            "n_parts": item["n_parts"],
            "source_split": item["source_split"],
            "source": item["source"],
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_payload = {
        "cohort_name": "physbrick_opsd_test_v1",
        "generation_authorized": False,
        "count": len(cases),
        "cases": cases,
    }
    sealed_path.write_text(json.dumps(sealed_payload, indent=2) + "\n")
    sealed_path.chmod(0o400)

    exclusion_path = out_dir / "test_exclusion_inputs.json"
    exclusion_payload = {
        "family_ids": sorted(item["family"] for item in selected),
        "inventories": [item["inventory"] for item in selected],
    }
    exclusion_path.write_text(json.dumps(exclusion_payload) + "\n")

    audit = {
        "pool_candidates": len(pool),
        "selected_count": len(cases),
        "target_min": target_min,
        "source_splits": dict(split_counts),
        "strata": dict(sorted(strata_counts.items())),
        "solver": solver_info,
        "sealed_sha256": hashlib.sha256(sealed_path.read_bytes()).hexdigest(),
        "sealed_mode": "0400",
    }
    (out_dir / "enrollment_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def sample_train_round_captions(
    round_idx: int,
    n_captions: int,
    *,
    exclude_families: set[str] | None = None,
    require_supported: bool = False,
    seed: int = 20261209,
) -> list[dict[str, Any]]:
    """Sample stratified TRAIN captions (Week 1 categories x 3-5/6-8/9-12) excluding all eval cohorts."""
    eligible = set(json.loads(FIT_AUDIT_FILE.read_text())["fit_families"])
    w1_cohorts = set(json.loads(WEEK1_EXCLUSION_FILE.read_text())["family_ids"])
    protected = set(json.loads(REPEAT_ENROLL_FILE.read_text())["ledger"]["protected_sink_families"])
    denied = w1_cohorts | protected | (exclude_families or set())

    supported = supported_part_ids_v3() if require_supported else None
    rows = {r["group_id"]: r for r in map(json.loads, FAMILY_FILE.open())}
    with np.load(DERIVED_NPZ) as d:
        ptr, pids = d["node_ptr"], d["part_ids"]

    candidates: dict[str, dict[str, Any]] = {}
    for g in sorted(eligible - denied):
        r = rows.get(g)
        if r is None or r["development_split"] != "TRAIN":
            continue
        i = r["graph_index"]
        inv = pids[int(ptr[i]) : int(ptr[i + 1])]
        if not (3 <= len(inv) <= 12):
            continue
        if supported is not None and not all(int(p) in supported for p in inv):
            continue
        candidates[g] = {"family": g, "source": r["raw_source_id"], "n_parts": int(len(inv))}

    src_to_fam = {v["source"]: k for k, v in candidates.items()}
    with lzma.open(CAPTIONS_SFT_XZ, "rt") as stream:
        for line in stream:
            obj = json.loads(line)
            fam = src_to_fam.get(obj["id"])
            if fam is not None:
                candidates[fam].setdefault("caption", obj["caption"])

    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for fam, item in candidates.items():
        if "caption" not in item:
            continue
        domain, band = classify_stratum(item["caption"], item["n_parts"])
        item["domain"] = domain
        item["size_band"] = band
        item["stratum"] = f"{domain}/{band}"
        strata[(domain, band)].append(item)

    for key in strata:
        strata[key].sort(key=lambda x: _digest(f"opsd-train-r{round_idx}-{seed}/{x['family']}"))

    # Proportional stratified allocation (largest remainder)
    total_avail = sum(len(v) for v in strata.values())
    target = min(n_captions, total_avail)
    shares = {k: divmod(target * len(v), total_avail) for k, v in strata.items()}
    alloc = {k: whole for k, (whole, _) in shares.items()}
    rem = target - sum(alloc.values())
    for k in sorted(shares, key=lambda k: (-shares[k][1], k))[:rem]:
        alloc[k] += 1

    chosen: list[dict[str, Any]] = []
    for k in sorted(strata):
        chosen.extend(strata[k][: alloc[k]])
    chosen.sort(key=lambda x: _digest(f"opsd-shuffle-r{round_idx}/{x['family']}"))
    for idx, item in enumerate(chosen, 1):
        item["id"] = f"R{round_idx}_{idx:05d}"
    return chosen


def build_category_pilot(
    *,
    per_category: int = 20,
    exclude_families: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build the 10-category x 20-caption = 200-caption diagnostic pilot (NOT for training)."""
    eligible = set(json.loads(FIT_AUDIT_FILE.read_text())["fit_families"])
    w1_cohorts = set(json.loads(WEEK1_EXCLUSION_FILE.read_text())["family_ids"])
    protected = set(json.loads(REPEAT_ENROLL_FILE.read_text())["ledger"]["protected_sink_families"])
    denied = w1_cohorts | protected | (exclude_families or set())

    supported = supported_part_ids_v3()
    rows = {r["group_id"]: r for r in map(json.loads, FAMILY_FILE.open())}
    with np.load(DERIVED_NPZ) as d:
        ptr, pids = d["node_ptr"], d["part_ids"]

    src_to_fam = {}
    fam_nparts = {}
    for g in sorted(eligible - denied):
        r = rows.get(g)
        if r is None or r["development_split"] != "TRAIN":
            continue
        i = r["graph_index"]
        inv = pids[int(ptr[i]) : int(ptr[i + 1])]
        if 3 <= len(inv) <= 12 and all(int(p) in supported for p in inv):
            src_to_fam[r["raw_source_id"]] = g
            fam_nparts[g] = int(len(inv))

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with lzma.open(CAPTIONS_SFT_XZ, "rt") as stream:
        for line in stream:
            obj = json.loads(line)
            fam = src_to_fam.get(obj["id"])
            if fam is None:
                continue
            first_sent = obj["caption"].split(".")[0]
            for cat_name, pat in PILOT_CATEGORIES.items():
                if pat.search(first_sent):
                    buckets[cat_name].append({
                        "family": fam,
                        "source": obj["id"],
                        "caption": obj["caption"],
                        "category": cat_name,
                        "n_parts": fam_nparts[fam],
                        "stratum": f"{cat_name}/{'3-5' if fam_nparts[fam] <= 5 else '6-8' if fam_nparts[fam] <= 8 else '9-12'}",
                    })
                    break

    pilot: list[dict[str, Any]] = []
    for cat_name in sorted(PILOT_CATEGORIES):
        items = sorted(buckets[cat_name], key=lambda x: _digest("opsd-pilot/" + x["family"]))
        if len(items) < per_category:
            raise RuntimeError(f"Category {cat_name!r} only has {len(items)} < {per_category} candidates")
        for j, item in enumerate(items[:per_category], 1):
            item["id"] = f"{cat_name}_{j:02d}"
            pilot.append(item)
    return pilot

"""Expand catalog_masses_v2 using explicit LDraw !KEYWORDS BrickLink mappings."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import bricknet

from ..catalog_mass_import import parse_part_catalog
from ..mass_properties import load_mass_registry

BL_KEYWORD_RE = re.compile(r"BrickLink\s+([A-Za-z0-9._-]+)", re.I)


def _extract_bricklink_keywords(ldraw_path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    lines = ldraw_path.read_text(errors="ignore").splitlines()[:40]
    for line in lines:
        if not line.startswith("0 !KEYWORDS"):
            continue
        for match in BL_KEYWORD_RE.finditer(line):
            token = match.group(1).rstrip(",;.").lower()
            if token and token not in seen:
                seen.add(token)
                ids.append(token)
    return ids


def expand_mass_registry(
    *,
    v2_path: Path = Path("data/physical_properties/catalog_masses_v2.json"),
    brickstore_zip: Path = Path("data/raw/physical_properties/brickstore_v2026.11.14-03.53_downloads.zip"),
    ldraw_parts_dir: Path = Path("data/resources/ldraw/parts"),
    out_path: Path = Path("data/physical_properties/catalog_masses_v3.json"),
    coverage_path: Path = Path("data/physical_properties/MASS_COVERAGE_v3.json"),
    base_profile_path: Path = Path("data/physical_properties/bricknet_training_cog_v3/checker_profile.json"),
    out_profile_path: Path = Path("data/physical_properties/opsd_checker_profile_v1.json"),
) -> dict:
    """Create catalog_masses_v3.json preserving all v2 rows and adding explicit BrickLink keyword matches."""
    v2_data = json.loads(v2_path.read_text())
    parts = {k: dict(v) for k, v in v2_data["parts"].items()}

    zip_bytes = brickstore_zip.read_bytes()
    archive_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    with zipfile.ZipFile(brickstore_zip) as zf:
        member_bytes = zf.read("items/P.xml")
    member_sha256 = hashlib.sha256(member_bytes).hexdigest()
    bs_rows, bs_aliases, _ = parse_part_catalog(member_bytes)

    catalog = bricknet.load_catalog()
    added: dict[str, dict] = {}
    ambiguous: dict[str, dict] = {}
    still_unmatched: list[str] = []

    for stem in catalog.id_to_stem:
        if stem in parts:
            continue
        dat_path = ldraw_parts_dir / f"{stem}.dat"
        if not dat_path.is_file():
            still_unmatched.append(stem)
            continue
        bl_ids = _extract_bricklink_keywords(dat_path)
        matches: dict[str, tuple[dict, str]] = {}
        for bid in bl_ids:
            if bid in bs_rows:
                matches[bid] = (bs_rows[bid], "LDRAW_KEYWORDS_BRICKLINK")
        if not matches:
            for bid in bl_ids:
                alts = sorted(bs_aliases.get(bid, ()))
                if len(alts) == 1:
                    cid = alts[0]
                    matches[cid] = (bs_rows[cid], "LDRAW_KEYWORDS_BRICKLINK_EXPLICIT_ALT")
        if not matches:
            still_unmatched.append(stem)
            continue
        distinct_masses = {row["mass_g"] for row, _ in matches.values()}
        if len(distinct_masses) > 1:
            ambiguous[stem] = {
                "bricklink_keywords": bl_ids,
                "candidates": {cid: row["mass_g"] for cid, (row, _) in matches.items()},
            }
            still_unmatched.append(stem)
            continue

        chosen_cid = sorted(matches)[0]
        row, match_method = matches[chosen_cid]
        dat_sha = hashlib.sha256(dat_path.read_bytes()).hexdigest()
        entry = {
            "catalog_item_id": row["catalog_item_id"],
            "mass_g": float(row["mass_g"]),
            "catalog_name": row["catalog_name"],
            "id_match": match_method,
            "ldraw_keyword_ids": bl_ids,
            "ldraw_file_sha256": dat_sha,
            "source_url": f"https://www.bricklink.com/v2/catalog/catalogitem.page?P={row['catalog_item_id']}",
            "source_release_url": v2_data["source_release_url"],
            "source_archive_sha256": archive_sha256,
            "source_member": "items/P.xml",
            "source_member_sha256": member_sha256,
            "accessed_utc_date": "2026-11-14",
            "evidence": "CATALOG_REPORTED_VIA_PUBLIC_BRICKSTORE_CACHE_AND_LDRAW_KEYWORDS_NOT_LOCALLY_MEASURED",
            "uncertainty_g": None,
            "material": "UNKNOWN",
            "color_and_mold_variation": "NOT_RESOLVED",
        }
        parts[stem] = entry
        added[stem] = entry

    now = datetime.now(timezone.utc).isoformat()
    v3_payload = {
        "schema": "e2brick_plus.catalog_masses.v1",
        "version": 3,
        "recorded_at_utc": now,
        "parent_registry": str(v2_path),
        "parent_count": len(v2_data["parts"]),
        "added_count": len(added),
        "parts": dict(sorted(parts.items())),
        "scope": "BrickNet canonical catalog mapped to positive reported BrickLink masses via BrickStore v2026.11.14 and explicit LDraw !KEYWORDS BrickLink IDs.",
        "source_release_url": v2_data["source_release_url"],
        "source_owner_statement": v2_data["source_owner_statement"],
        "weight_quality_source": v2_data["weight_quality_source"],
        "quality": v2_data["quality"],
        "mapping_policy": "Preserve v2 verbatim; for unmatched stems, require explicit LDraw !KEYWORDS BrickLink ID matching BrickStore P.xml with unique mass_g. Zero heuristic suffix stripping.",
        "not_covered": v2_data["not_covered"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(v3_payload, indent=2) + "\n")

    # Validate through existing loader
    load_mass_registry.cache_clear()
    loaded = load_mass_registry(str(out_path))
    assert len(loaded) == len(parts)

    coverage_payload = {
        "recorded_at_utc": now,
        "v2_count": len(v2_data["parts"]),
        "v3_count": len(parts),
        "added_count": len(added),
        "ambiguous_multi_mass_count": len(ambiguous),
        "ambiguous": ambiguous,
        "still_unmatched_count": len(still_unmatched),
        "catalog_total": len(catalog.id_to_stem),
        "v3_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    coverage_path.write_text(json.dumps(coverage_payload, indent=2) + "\n")

    base_prof = json.loads(base_profile_path.read_text())
    opsd_prof = {
        **base_prof,
        "name": "physbrick_opsd_v1",
        "mass_registry": str(out_path),
        "ground_seating_mode": "seat_lowest_vertex",
        "mechanics_profile": "finite_wrench_v1",
        "articulated_force_capacity_n": 0.2,
        "articulated_moment_capacity_nm": 0.001,
        "friction_pin_axial_n": 0.2,
        "friction_pin_holding_nm": 0.001,
        "click_hinge_holding_nm": 0.001,
        "missing_stud_hinge": "legacy",
        "report_connection_loads": True,
        "parameter_evidence": "Catalog-reported masses (v3 with explicit LDraw BrickLink keywords), CAD-estimated centres (cog_v3), uncalibrated stud/pin/click-hinge capacities and friction.",
    }
    out_profile_path.write_text(json.dumps(opsd_prof, indent=2) + "\n")
    return coverage_payload


if __name__ == "__main__":
    summary = expand_mass_registry()
    print(json.dumps({k: v for k, v in summary.items() if k != "ambiguous"}, indent=2))

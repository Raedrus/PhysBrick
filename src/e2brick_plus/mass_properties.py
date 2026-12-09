"""Versioned catalog mass lookup with explicit, optional engineering fallback."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


@lru_cache(maxsize=8)
def load_mass_registry(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 'e2brick_plus.catalog_masses.v1':
        raise ValueError('unrecognized mass registry')
    rows = data['parts']
    for stem, row in rows.items():
        if not np.isfinite(row['mass_g']) or row['mass_g'] <= 0 or not row['source_url']:
            raise ValueError('invalid reported mass: '+stem)
    return rows


def resolve_mass(stem, aabb_volume_m3, profile):
    """No heuristic part-ID stripping or automatic material assignment."""
    registry = load_mass_registry(str(Path(profile['mass_registry']).resolve()))
    row = registry.get(stem)
    if row is not None:
        return row['mass_g']/1000, {'method':'CATALOG_REPORTED', **row}
    if profile['mass_mode'] == 'catalog_only':
        return None, {'method':'UNKNOWN', 'reason':'no_verified_catalog_mass', 'part_stem':stem}
    if profile['mass_mode'] != 'catalog_then_aabb':
        raise ValueError('unknown mass mode')
    mass = aabb_volume_m3*profile['effective_density_kg_m3']
    return mass, {'method':'AABB_ENGINEERING_ESTIMATE', 'part_stem':stem,
                  'effective_density_kg_m3':profile['effective_density_kg_m3'],
                  'note':'Effective bulk parameter, not ABS resin density or solid plastic volume.'}

def load_part_centres(path):
    """Load the catalog in its native part frame; include its identity in receipts."""
    path = Path(path).resolve()
    stat = path.stat()
    return _part_centres(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _part_centres(path, mtime_ns, size):
    raw = path.read_bytes()
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            ids, stems = arrays['bricknet_part_id'], arrays['ldraw_id']
            coords, statuses = arrays['cog_ldu'], arrays['status']
            layout = arrays['id_layout'].item() if 'id_layout' in arrays else 'dense'
    except (BadZipFile, EOFError) as exc:
        raise ValueError('corrupt centre-of-gravity archive') from exc
    if (ids.ndim != 1 or stems.shape != ids.shape or statuses.shape != ids.shape or
            coords.shape != (len(ids), 3) or not np.issubdtype(ids.dtype, np.integer) or
            len(set(stems)) != len(stems)):
        raise ValueError('invalid centre-of-gravity catalog dimensions or identifiers')
    if layout == 'bricknet_sparse_v1':
        # Graphs address parts by the original vocabulary index, including gaps.
        from bricknet import load_catalog
        vocabulary = load_catalog().id_to_stem
        if (np.any(ids < 0) or np.any(ids >= len(vocabulary)) or
                np.any(ids[1:] <= ids[:-1]) or any(vocabulary[i] != s for i, s in zip(ids, stems))):
            raise ValueError('invalid sparse centre-of-gravity catalog identifiers')
        all_stems = np.asarray(vocabulary)
        all_coords = np.full((len(vocabulary), 3), np.nan)
        all_statuses = np.full(len(vocabulary), 'OUT_OF_SCOPE', dtype=np.result_type(statuses, 'U12'))
        all_coords[ids], all_statuses[ids] = coords, statuses
        stems, coords, statuses = all_stems, all_coords, all_statuses
    elif layout != 'dense' or not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError('invalid centre-of-gravity catalog dimensions or identifiers')
    return stems, coords, statuses, hashlib.sha256(raw).hexdigest()

"""Import explicitly assigned hardware calibration and blind validation records."""
import csv
import math


ROLES = {'calibration', 'validation_specimen', 'validation_assembly'}
FAILURES = {'holds_pose', 'slip', 'rotation', 'separation', 'tipping', 'indeterminate'}
FIELDS = (
    'specimen_id', 'role', 'family', 'part_a', 'part_b', 'connector_a', 'connector_b',
    'variant', 'replicate', 'angle_deg', 'lever_arm_m', 'load_n', 'load_uncertainty_n',
    'displacement_m', 'rotation_deg', 'observed_failure', 'support_id', 'pose_id', 'provenance',
)


def import_measurements(path):
    """Keep observations and treatment assignments. Derive no capacity constants."""
    records, assignments, observed = [], {}, set()
    with open(path, newline='', encoding='utf-8') as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames is None or set(FIELDS) - set(rows.fieldnames):
            raise ValueError('incomplete measurement schema')
        for row in rows:
            if any(not row.get(k, '').strip() for k in FIELDS):
                raise ValueError(f'blank required measurement field on line {rows.line_num}')
            sid, role = row['specimen_id'], row['role']
            if role not in ROLES or row['observed_failure'] not in FAILURES:
                raise ValueError(f'unknown role or observation on line {rows.line_num}')
            if assignments.setdefault(sid, role) != role:
                raise ValueError(f'specimen crosses calibration and validation: {sid}')
            for field in ('replicate', 'connector_a', 'connector_b'):
                row[field] = int(row[field])
            if row['replicate'] < 1 or min(row['connector_a'], row['connector_b']) < 0:
                raise ValueError('invalid replicate or connector index')
            for field in FIELDS[9:15]:
                row[field] = float(row[field])
                if not math.isfinite(row[field]) or (field != 'angle_deg' and row[field] < 0):
                    raise ValueError('invalid measurement magnitude')
            key = (sid, row['replicate'], row['angle_deg'], row['load_n'])
            if key in observed:
                raise ValueError(f'duplicate measurement: {key}')
            observed.add(key)
            records.append(row)
    return records

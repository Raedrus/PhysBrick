"""Enroll and chmod 0o400 seal >=320 fresh test cohort + generate TRAIN round caption schedules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from e2brick_plus.opsd.cohorts import enroll_sealed_test_cohort, sample_train_round_captions

OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/cohorts")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--target-min", type=int, default=320)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--captions-per-round", type=int, default=5000)
    p.add_argument("--pilot-cohort", type=Path, default=Path("outputs/thesis_physics/physbrick_opsd_20261209/category_pilot/pilot_cohort.json"))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sealed_path = args.out / "test_cohort_SEALED.json"
    if not sealed_path.exists():
        audit = enroll_sealed_test_cohort(args.out, target_min=args.target_min)
        print("Enrolled sealed test cohort:", json.dumps(audit, indent=2), flush=True)
    else:
        print("Sealed test cohort already present:", sealed_path, flush=True)

    excl_test = set(json.loads((args.out / "test_exclusion_inputs.json").read_text())["family_ids"])
    used_train = set(excl_test)
    if args.pilot_cohort.is_file():
        used_train.update(c["family"] for c in json.loads(args.pilot_cohort.read_text())["cases"])

    for r in range(1, args.rounds + 1):
        r_path = args.out / f"train_round_{r}_captions.json"
        if not r_path.exists():
            cases = sample_train_round_captions(r, args.captions_per_round, exclude_families=used_train)
            r_path.write_text(json.dumps({"round": r, "count": len(cases), "cases": cases}, indent=2) + "\n")
            print(f"Round {r} captions written: {len(cases)}", flush=True)
        else:
            cases = json.loads(r_path.read_text())["cases"]
        used_train.update(c["family"] for c in cases)


if __name__ == "__main__":
    main()

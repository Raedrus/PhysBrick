"""Measure stock generation length and common collision-free prefixes."""

import argparse
import json
from pathlib import Path

import bricknet
from bricknet.score import collision_free_prefix

from e2brick_plus.opsd.physics import replay_opsd
from experiments.assembly_experience.procedure_model import steps


def count(row):
    code = row["text"].rstrip("\n")
    if code:
        code += "\n"
    native = bricknet.parse_sample(code)
    parsed = len(native.tree.parts)
    stock = collision_free_prefix(native.tree) if parsed else 0
    _, receipts = replay_opsd(code, mechanics=False)
    shared = sum(event["accepted"] for event in receipts)
    return {
        "sample": row["sample"], "proposed": len(steps(code)), "parsed": parsed,
        "stock_collision_free": stock, "shared_geometry_prefix": shared,
        "common_geometry_prefix": min(stock, shared) if stock is not None else None,
        "shared_geometry_stop": next((event["geometry"] for event in receipts if not event["accepted"]), None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draws", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [count(json.loads(line)) for line in args.draws.read_text().splitlines()]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

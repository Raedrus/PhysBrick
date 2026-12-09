"""Compare geometry and nominal full-branch outcomes on identical supplied candidates."""
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path
import sys

from base import PROFILE, read, write
from e2brick_plus.articulated_physics import check_articulated_realization
from e2brick_plus.backend import check_collision, validate_graph
from oracle_branch_probe import oracle
from register_operation_value import RESOURCES, receipt


def geometry(graph):
    checks = dict(connection=validate_graph(graph),
                  edge_realization=check_articulated_realization(graph, graph.transforms),
                  collision=check_collision(graph.part_ids, graph.transforms, RESOURCES))
    status = next((x for x in ("FAIL", "UNKNOWN") if any(g.status == x for g in checks.values())), "PASS")
    return dict(status=status, **{name: asdict(verdict) for name, verdict in checks.items()})


def run(root):
    profile = read(PROFILE)
    design = {"nominal": {}, "geometry": None, "friction_025": {"friction": 0.25},
              "friction_075": {"friction": 0.75}, "strength_half": {"strength_scale": 0.5},
              "strength_double": {"strength_scale": 2.0}}
    counts = {name: Counter() for name in design}
    for case in read(root / "schedule.json")["cases"]:
        folder = root / "fresh" / case["source"]
        inp, choices = (read(folder / name) for name in ("input.json", "choices.json"))
        variants = {}
        for name, overrides in design.items():
            check = geometry if overrides is None else partial(receipt, profile=dict(profile, **overrides))
            try:
                report = oracle(inp["row"], dict(inp["plan"], branches=choices["union"]), check)
            except AssertionError:
                if overrides is None:
                    raise
                # The starting graph is tested separately to preserve from-start qualification.
                from e2brick_plus.decisions import graph_from_payload
                verdict = check(graph_from_payload(inp["row"]["fork"]))
                if verdict["status"] == "PASS":
                    raise
                report = dict(winners=[], branches=[], starting_verdict=verdict)
            variants[name] = report
            counts[name].update(cases=1, families_with_winner=bool(report["winners"]),
                                complete_branches=len(report["winners"]))
            counts[name].update(branch["status"] for branch in report["branches"])
        assert variants["nominal"]["winners"] == read(folder / "replay.json")["winners"]
        qualified = set(variants["geometry"]["winners"])
        for index in qualified:
            branch = variants["nominal"]["branches"][index]
            counts["nominal"]["geometry_qualified_" + branch["status"]] += 1
            if branch["failed_at"]:
                counts["nominal"][branch["failed_at"] + "_" + branch["status"]] += 1
        write(folder / "geometry_load_replay.json", variants)
    write(root / "geometry_load_summary.json", counts)
    print(counts, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

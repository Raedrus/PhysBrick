"""Qualify the first identity-frame BFS program that passes for each frozen TRAIN family."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import bricknet
from bricknet.graph import sample_tree
from bricknet.tree import serialize_tree

from attachments import graphs
from checked_io import save
from controller import replay
from procedure_model import steps
from stage11_enroll import Registry, captions_for
from week2 import (BASE, EXCLUSION, FIT_SOURCE, GT, IDENTITY, fingerprint, read, require_reference,
                   save_rows, stable_boundary, tokenizer_only)

MIN_VERIFIED = 200
RESERVE_LIMIT = 500


def verify(family, graph):
    programs, failures = set(), Counter()
    attempts = 0
    for root in sorted(graph.components[0]):
        attempts += 1
        try:
            program = serialize_tree(sample_tree(graph, method="bfs", seed=root))
        except (IndexError, KeyError, ValueError):
            failures["serialization"] += 1
            continue
        if program in programs:
            failures["duplicate_program"] += 1
            continue
        programs.add(program)
        if bricknet.parse_sample(program).error is not None:
            failures["parse"] += 1
            continue
        actions = list(steps(program))
        if len(actions) != len(graph.part_ids):
            failures["incomplete_source_tree"] += 1
            continue
        state, receipts = replay(program, IDENTITY, mechanics=True)
        if state is None:
            last = receipts[-1]
            load = last.get("load")
            reason = f"{load['status']}/{load['reason']}" if load else last["geometry"]
            failures[reason] += 1
            continue
        assert state.depth == len(graph.part_ids) and len(receipts) == state.depth
        assert all(r.get("load", {}).get("status") == "PASS" for r in receipts)
        return dict(family=family, verdict="PASS", bfs_root=int(root), attempts=attempts, failures=failures,
                    actions=actions, load_hashes=[r["load"]["input_sha256"] for r in receipts])
    return dict(family=family, verdict="NO_PASSING_ROOT", bfs_root=None, attempts=attempts,
                failures=failures, actions=[], load_hashes=[])


def replay_families(executor, registry, families):
    sources = [graph for _, graph in graphs((registry.rows[g] for g in families), registry.arrays)]
    results = []
    for index, result in enumerate(executor.map(verify, families, sources, chunksize=8), 1):
        if index % 100 == 0:
            print("GT replayed", index, "of", len(families), flush=True)
        results.append(result)
    return results


def main():
    reference = require_reference()
    cohort_path = BASE / "harvest_cohort.json"
    reserve_path = BASE / "reserve_pool.json"
    cohort = read(cohort_path)["cases"]
    harvest = [row["family"] for row in cohort]
    reserve = read(reserve_path)["family_ids"]
    frozen = set(harvest) | set(reserve)
    assert len(harvest) == 1500 and len(reserve) == 2775 and len(frozen) == 4275
    assert not frozen & set(read(EXCLUSION)["family_ids"])
    eligible = read(FIT_SOURCE)["fit_families"]
    assert len(eligible) == 50_892 and frozen <= set(eligible)
    registry = Registry()
    assert all(registry.rows[g]["development_split"] == "TRAIN" and registry.full(g) for g in frozen)
    GT.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=6) as executor:
        results = replay_families(executor, registry, harvest)
        reserve_scanned = []
        if sum(r["verdict"] == "PASS" for r in results) < MIN_VERIFIED:
            reserve_scanned = reserve[:RESERVE_LIMIT]
            results.extend(replay_families(executor, registry, reserve_scanned))
    captions = {row["family"]: row["caption"] for row in cohort}
    if reserve_scanned:
        captions.update(captions_for(registry, reserve_scanned))
    tokenizer = tokenizer_only()
    rows = []
    boundary_drops = 0
    for result in results:
        if result["verdict"] != "PASS":
            continue
        prefix = ""
        family = result["family"]
        for action in result.pop("actions"):
            if stable_boundary(tokenizer, prefix, action):
                rows.append(dict(family=family, caption=captions[family], prefix=prefix, target=action,
                                 kind="gt_step", is_eos=False))
            else:
                boundary_drops += 1
            prefix += action
        rows.append(dict(family=family, caption=captions[family], prefix=prefix, target="",
                         kind="gt_eos", is_eos=True))
    save_rows(GT / "gt_complete_rows.jsonl", rows)
    verdicts = Counter(result["verdict"] for result in results)
    kinds = Counter(row["kind"] for row in rows)
    n_families = len({row["family"] for row in rows})
    assert n_families == kinds["gt_eos"] == verdicts["PASS"]
    roots = sum(result["attempts"] for result in results)
    failures = sum((result["failures"] for result in results), Counter())
    assert roots == sum(failures.values()) + n_families
    audit = dict(status="PASS" if n_families >= MIN_VERIFIED else "STOPPED_GT_SHORTFALL", m_ref=reference,
                 harvest_families=len(harvest), reserve_families=len(reserve), reserve_scanned=len(reserve_scanned),
                 reserve_scanned_ids=reserve_scanned, verified_families=n_families, minimum_verified=MIN_VERIFIED,
                 roots_considered=roots, verdicts=verdicts, root_failures=failures, rows=kinds,
                 boundary_drops=boundary_drops, checks=results,
                 frozen_inputs_sha256={str(path): fingerprint(path) for path in
                                       (cohort_path, reserve_path, BASE / "decision.json", FIT_SOURCE)})
    report = (
        "# Stage 2.0b · Ground-truth EOS corpus with candidate BFS roots\n\n"
        f"Reused the frozen {len(harvest):,}-family TRAIN cohort and the official BrickNet SFT model decision. "
        f"Considered {roots:,} BFS roots in source-node order and skipped {failures['duplicate_program']:,} "
        f"duplicate programs. Scanned {len(reserve_scanned):,} reserve families.\n\n"
        f"{n_families:,} families passed all prefixes in the Identity frame and supplied {kinds['gt_eos']:,} EOS "
        f"labels and {kinds['gt_step']:,} build steps. The tokenizer boundary check dropped {boundary_drops:,} "
        f"build steps. The {MIN_VERIFIED}-family gate {'passed' if n_families >= MIN_VERIFIED else 'failed'}.\n"
    )
    with (GT / "GT_REPORT.md").open("x") as stream:
        stream.write(report)
    save(GT / "gt_corpus_audit.json", audit)
    print(audit["status"], n_families, dict(kinds), flush=True)
    if n_families < MIN_VERIFIED:
        raise SystemExit(f"Only {n_families} verified GT families after permitted reserve scan")


if __name__ == "__main__":
    main()

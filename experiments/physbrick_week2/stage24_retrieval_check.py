"""Compare retrieval on and off for the same fitted Week 2 policy."""
import argparse
from collections import Counter
import gc

import torch

from checked_io import save
from stage11_enroll import Registry
from stage12_run import evaluate
from stage23_eval import interval_table, paired, scored_records, summarize, table
from week2 import (BASE, DEV, EVAL, EXCLUSION, FIT, FIT_SOURCE, RETRIEVAL, WEEK1, fingerprint, load_model, read,
                   register, require_reference, run_generation)

ARMS = {"retrieval_one_step": ("one_step", 4), "retrieval_sequence": ("sequence", 4)}
SOURCE = WEEK1.parent / "step2_memory_20261208/bank.json"


def qualify_bank(resume):
    source = read(SOURCE)
    reserved = set(read(EXCLUSION)["family_ids"])
    fitted = set(read(FIT_SOURCE)["fit_families"])
    registry = Registry()
    seen = {row["family"] for kind in ("single", "linked") for row in source[kind]}
    fit_families = seen & fitted
    assert len(reserved) == 144 and not fit_families & reserved
    assert all(registry.rows[g]["development_split"] == "TRAIN" for g in fit_families)
    bank = {kind: [row for row in source[kind] if row["family"] in fit_families] for kind in ("single", "linked")}
    assert all(bank.values())
    path = RETRIEVAL / "bank.json"
    if resume and path.exists():
        assert read(path) == bank
    else:
        save(path, bank)
        save(RETRIEVAL / "bank_audit.json", dict(families=len(fit_families), single=len(bank["single"]),
             linked=len(bank["linked"]), dropped_families=len(seen - fit_families),
             overlap=len(fit_families & reserved), source_sha256=fingerprint(SOURCE),
             fit_scope_sha256=fingerprint(FIT_SOURCE), exclusion_sha256=fingerprint(EXCLUSION)))
    return bank


def report(best, groups, root):
    metrics = ("committed_retrieval", "checked_vqa", "checks", "seconds")
    summaries = {arm: summarize(group) for arm, group in groups.items()}
    comparisons = {f"{arm} minus retrieval_off": paired(groups[arm], groups["retrieval_off"], metrics) for arm in ARMS}
    commits = {}
    for arm in ARMS:
        tally = Counter()
        for path in (root / "memory_pilot" / arm).glob("*/*.json"):
            tally.update(e["source"] for e in read(path)["trace"] if e["committed"] and "donor" in e)
        commits[arm] = tally
    save(RETRIEVAL / "results.json", dict(best_phys=best, summaries=summaries, paired=comparisons, commits=commits))
    bank = read(RETRIEVAL / "bank_audit.json")
    body = [
        "# Stage 2.4 · Same-policy procedure retrieval",
        f"Compared `{best}` with retrieval off, one-step retrieval and sequence retrieval. All three arms used "
        f"the same root policy, catalogue, model and inference ceilings. The filtered TRAIN bank retained "
        f"{bank['families']} families, including {bank['single']} single and {bank['linked']} linked records. "
        f"The pinned fit scope excluded {bank['dropped_families']} source families.",
        f"Committed retrieval totals were {sum(commits['retrieval_one_step'].values())} for one-step "
        f"and {sum(commits['retrieval_sequence'].values())} for sequence.",
        table(summaries, metrics),
        interval_table(comparisons),
    ]
    with (RETRIEVAL / "REPORT.md").open("x") as stream:
        stream.write("\n\n".join(body) + "\n")
    print(dict(best=best, commits=commits), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    best = read(EVAL / "decision.json")["best_phys"]
    if (RETRIEVAL / "REPORT.md").exists():
        raise FileExistsError(RETRIEVAL / "REPORT.md")
    reference = require_reference()
    RETRIEVAL.mkdir(exist_ok=args.resume)
    bank = qualify_bank(args.resume)
    root = RETRIEVAL / "generation"
    register(root, DEV, ARMS, reference, resume=args.resume,
             extra_files=(BASE / "decision.json", EVAL / "decision.json", RETRIEVAL / "bank.json"))
    adapter = FIT / best / "adapter"
    weight_hash = fingerprint(adapter / "adapter_model.safetensors")
    assert weight_hash == read(FIT / best / "fit.json")["adapter_sha256"]
    model, tokenizer = load_model(reference, adapter)
    run_generation(root, model, tokenizer, ARMS, adapter=weight_hash, bank=bank)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(root, ARMS)
    groups = {arm: scored_records(root, arm, proposal_metrics=False) for arm in ARMS}
    groups["retrieval_off"] = scored_records(EVAL / "physbrick_w4", best, proposal_metrics=False)
    report(best, groups, root)


if __name__ == "__main__":
    main()

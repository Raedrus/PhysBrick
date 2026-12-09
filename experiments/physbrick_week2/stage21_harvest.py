"""Harvest two on-policy Full Catalogue rollouts per enrolled TRAIN family."""
import argparse

from checked_io import save
from week2 import BASE, GT, HARVEST, fingerprint, load_model, read, register, require_reference, run_generation, ADAPTER

ARMS = {"physbrick_expanded": ("catalogue", 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert read(GT / "gt_corpus_audit.json")["status"] == "PASS"
    choice = require_reference()
    cohort = BASE / "harvest_cohort.json"
    assert len(read(cohort)["cases"]) == 1500
    generation = HARVEST / "generation"
    register(generation, cohort, ARMS, choice, resume=args.resume, extra_files=[BASE / "decision.json", GT / "gt_corpus_audit.json"])
    if (generation / "complete.json").is_file():
        raise FileExistsError(generation / "complete.json")
    model, tokenizer = load_model(choice)
    adapter = fingerprint(ADAPTER / "adapter_model.safetensors") if choice == "ordinary_sft_merged" else None
    run_generation(generation, model, tokenizer, ARMS, adapter=adapter)
    paths = list((generation / "memory_pilot").glob("*/*/*.json"))
    assert len(paths) == 3000
    save(generation / "complete.json", dict(runs=len(paths), m_ref=choice))
    print("Certified", len(paths), "TRAIN runs", flush=True)


if __name__ == "__main__":
    main()

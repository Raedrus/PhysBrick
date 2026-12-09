"""Compare official BrickNet SFT with the archived Week 1 ordinary adapter."""
import argparse
from collections import Counter
import gc

import torch

from checked_io import save
from stage12_run import comparison, endpoint_metrics, evaluate, formatted_intervals, formatted_means, means
from week2 import BASE, DEV, WEEK1, fingerprint, load_model, read, reference_files, register, run_generation

ARMS = {"base_native_w4": ("native", 4), "base_physbrick_w4": ("catalogue", 4)}
ARCHIVE = {
    "base_native_w4": (WEEK1 / "stage12_root", "native"),
    "base_physbrick_w4": (WEEK1 / "stage13_collision_vs_load", "physbrick_expanded"),
}
THRESHOLDS = {"base_physbrick_w4": .398, "base_native_w4": .3221}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (BASE / "decision.json").is_file():
        raise FileExistsError(BASE / "decision.json")
    register(BASE, DEV, ARMS, "bricknet_sft", resume=args.resume)
    if len(list((BASE / "memory_pilot").glob("*/*/*.json"))) != 200:
        model, tokenizer = load_model("bricknet_sft")
        run_generation(BASE, model, tokenizer, ARMS)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    evaluate(BASE, ARMS)
    groups = endpoint_metrics(BASE)
    assert set(groups) == set(ARMS) and all(len(group) == 100 for group in groups.values())
    paired = {f"{arm} minus Week 1 {old}": comparison(groups[arm], endpoint_metrics(folder)[old])
              for arm, (folder, old) in ARCHIVE.items()}
    summary = means(groups)
    scores = {arm: summary[arm]["checked_vqa"]["mean"] for arm in ARMS}
    choice = "bricknet_sft" if any(scores[arm] >= cutoff for arm, cutoff in THRESHOLDS.items()) else "ordinary_sft_merged"
    eos = {}
    for arm in ARMS:
        counts = Counter(read(p)["stop"] for p in (BASE / "memory_pilot" / arm).glob("*/*.json"))
        eos[arm] = counts["eos"]
        assert sum(counts.values()) == 100
    save(BASE / "results.json", dict(arms=summary, paired=paired, eos_stop_count=eos))
    files = {str(path): fingerprint(path) for path in reference_files(choice)}
    body = [
        "# Stage 2.0 · Starting-model audit",
        "Both official BrickNet arms used the frozen Week 1 catalogue inputs and the same 50 DEV families "
        "and two seeds. Independent replay qualified all nonempty builds. Empty builds contribute zero qualified VQA.",
        formatted_means(summary),
        f"Observed EOS stops were {eos['base_native_w4']}/100 for native and {eos['base_physbrick_w4']}/100 "
        "for PhysBrick.",
        f"The registered rule selected `{choice}`. The qualified VQA thresholds were 0.3221 for native "
        "and 0.398 for PhysBrick, with either sufficient to retain official BrickNet SFT.",
        formatted_intervals(paired),
    ]
    with (BASE / "REPORT.md").open("x") as stream:
        stream.write("\n\n".join(body) + "\n")
    save(BASE / "decision.json", dict(m_ref=choice, scores=scores, thresholds=THRESHOLDS, reference_files=files))
    print(choice, scores, eos, flush=True)


if __name__ == "__main__":
    main()

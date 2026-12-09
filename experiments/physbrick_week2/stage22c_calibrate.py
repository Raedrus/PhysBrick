"""Freeze one DPOP checkpoint using the registered TRAIN reserve calibration panel."""

import argparse
import gc

import torch

from attachments import digest
from checked_io import save
from stage11_enroll import Registry, captions_for
from stage22b_common import CAL, TRAIN, arm_summaries, checked_adapter, generate_interleaved, score_regime
from stage23_eval import interval_table, paired, table
from week2 import BASE, DEV, EXCLUSION, FIT_SOURCE, GT, fingerprint, read, register, require_reference

CANDIDATES = {f"{arm}_{step:03d}": (arm, step) for arm in ("dpop_eq", "dpop_mixed") for step in (75, 150)}
METRICS = ("checked_vqa", "all_prefix_pass", "second_piece", "checked_parts", "mean_unique_complete_per_4",
           "pool_exhausted", "early_eos_le4", "placements_per_part", "checks_per_part", "seconds",
           "offline_replay_failure", "wall_time_overrun")


def calibration_cohort(resume):
    sources = dict(reserve=BASE / "reserve_pool.json", harvest=BASE / "harvest_cohort.json",
                   old_replay=BASE / "gt_corpus_audit.json", revised_replay=GT / "gt_corpus_audit.json",
                   exclusion=EXCLUSION, dev=DEV, fitted=FIT_SOURCE)
    reserve = read(sources["reserve"])["family_ids"]
    assert len(reserve) == len(set(reserve)) == 2775
    prior = {row["family"] for row in read(sources["old_replay"])["checks"]}
    remaining = set(reserve) - prior
    assert len(set(reserve) & prior) == 500 and len(remaining) == 2275
    harvest = {row["family"] for row in read(sources["harvest"])["cases"]}
    revised = read(sources["revised_replay"])
    revised_ids = {row["family"] for row in revised["checks"]} | set(revised["reserve_scanned_ids"])
    deny = set(read(EXCLUSION)["family_ids"])
    dev = {case["family"] for case in read(DEV)["cases"]}
    fitted = set(read(FIT_SOURCE)["fit_families"])
    assert len(deny) == 144 and len(dev) == 50 and dev <= deny
    assert not (remaining & (harvest | revised_ids | deny | dev)) and remaining <= fitted
    salt = "physbrick-dpop-cal-v1/"
    selected = sorted(remaining, key=lambda family: (digest(salt + family), family))[:60]
    cohort = CAL / "cal_cohort.json"
    audit_path = CAL / "cal_split_audit.json"
    audit = dict(input_sha256={str(p): fingerprint(p) for p in sources.values()}, salt=salt,
                 reserve=2775, removed_old_replay=500, eligible=2275, selected=selected,
                 overlap_harvest=0, overlap_revised_replay=0, overlap_protected=0, overlap_dev=0,
                 all_in_catalogue_fit_train=True)
    if resume and cohort.is_file() and audit_path.is_file():
        assert read(audit_path) == audit
        assert [case["family"] for case in read(cohort)["cases"]] == selected
    else:
        registry = Registry()
        captions = captions_for(registry, selected)
        cases = [dict(id=f"R{i:02d}", family=family, caption=captions[family],
                      source=registry.rows[family]["raw_source_id"]) for i, family in enumerate(selected, 1)]
        save(cohort, dict(cases=cases))
        save(audit_path, audit)
    return cohort, audit_path


def selection(arms):
    base = arms["base_ref"]
    eligible = []
    qualifications = {}
    for label in CANDIDATES:
        row = arms[label]
        value = row["mean_unique_complete_per_4"]["mean"]
        rules = dict(replay=row["offline_replay_failure"]["numerator"] == 0,
                     stability=row["all_prefix_pass"]["mean"] >= base["all_prefix_pass"]["mean"] - .02,
                     diversity=value is not None and value >= 3.20)
        qualifications[label] = rules
        if all(rules.values()):
            eligible.append(label)
    winner = max(eligible, key=lambda arm: (arms[arm]["checked_vqa"]["mean"],
                                            -arms[arm]["checks_per_part"]["mean"])) if eligible else None
    floor = base["checked_vqa"]["mean"] - .01
    gate = winner is not None and arms[winner]["checked_vqa"]["mean"] >= floor
    return dict(gate=gate, selected=winner, best_dpop=CANDIDATES[winner] if winner else None,
                eligible=eligible, qualifications=qualifications, checked_vqa_floor=floor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    training = TRAIN / "decision.json"
    assert read(training)["gate"], "Stage 2.2b gate failed"
    assert not (CAL / "decision.json").exists(), "Stage 2.2c decision already saved"
    reference = require_reference()
    assert reference == read(training)["m_ref"]
    cohort, audit = calibration_cohort(args.resume)
    policies = {"base_ref": (None, None), **{label: checked_adapter(*config) for label, config in CANDIDATES.items()}}
    adapter_files = [path / name for path, _ in policies.values() if path is not None
                     for name in ("adapter_config.json", "adapter_model.safetensors")]
    root = CAL / "physbrick_w4"
    register(root, cohort, {arm: ("catalogue", 4) for arm in policies}, reference, resume=args.resume,
             extra_files=(training, audit, *adapter_files))
    generate_interleaved(root, reference, policies, "catalogue", 4)
    gc.collect()
    torch.cuda.empty_cache()
    groups = score_regime(root, policies)
    arms = arm_summaries(groups)
    comparisons = {f"{arm} minus base_ref": paired(groups[arm], groups["base_ref"], METRICS)
                   for arm in CANDIDATES}
    verdict = selection(arms)
    save(CAL / "results.json", dict(arms=arms, paired=comparisons, runs=600, m_ref=reference))
    verdict["results_sha256"] = fingerprint(CAL / "results.json")
    body = ["# Stage 2.2c · TRAIN reserve calibration",
            "Sixty adapter-held-out TRAIN families with two seeds entered each comparison. These families were "
            "available to the frozen catalogue fit. Each policy used merged inference. The 95% intervals resample "
            "families with both seeds. Stop intervals are differences in proportions.",
            f"The calibration gate {'passed' if verdict['gate'] else 'failed'}. "
            f"Selected checkpoint `{verdict['selected']}`. The VQA floor was {verdict['checked_vqa_floor']:.4f}.",
            table(arms, ("checked_vqa", "all_prefix_pass", "second_piece", "checked_parts", "mean_unique_complete_per_4",
                         "pool_exhausted_count", "early_eos_le4_count", "placements_per_part", "checks_per_part", "seconds")),
            interval_table(comparisons)]
    (CAL / "REPORT.md").write_text("\n\n".join(body) + "\n")
    save(CAL / "decision.json", verdict)
    print(f"Stage 2.2c gate {'PASS' if verdict['gate'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()

"""Run the frozen DPOP checkpoint and matched merged controls on exposed DEV."""

import argparse
import gc

import torch

from checked_io import save
from stage22b_common import CAL, EVAL, OUT, TRAIN, arm_summaries, checked_adapter, generate_interleaved, score_regime
from stage22b_train import require_preflight, verify_inputs
from stage23_eval import REGIMES, interval_table, paired, table
from week2 import DEV, fingerprint, read, register, require_reference

CONTROLS = ("base_ref", "winner_sft_noeos", "dpop_collision")


def decision_report(arms):
    def values(regime, metric, control):
        return arms[regime]["best_dpop"][metric]["mean"], arms[regime][control][metric]["mean"]

    def beats(regime, metric, control):
        left, right = values(regime, metric, control)
        return left is not None and right is not None and left > right

    def lower(regime, metric):
        left, right = values(regime, metric, "base_ref")
        return left is not None and right is not None and left < right

    stability = {}
    for regime in REGIMES:
        left, right = values(regime, "all_prefix_pass", "base_ref")
        stability[regime] = (left >= right - .02 and
                             arms[regime]["best_dpop"]["offline_replay_failure"]["numerator"] == 0)
    standalone_metrics = ("first_proposal_eq_pass", "checked_vqa")
    standalone = (all(beats("native_w1", key, "base_ref") for key in standalone_metrics) and
                  any(beats("native_w1", key, "dpop_collision") for key in standalone_metrics))
    candidate = arms["physbrick_w1"]["best_dpop"]
    base = arms["physbrick_w4"]["base_ref"]
    route_a = (candidate["checked_vqa"]["mean"] >= base["checked_vqa"]["mean"] - .01 and
               all(candidate[key]["mean"] < base[key]["mean"] for key in ("draws", "placements", "checks", "seconds")))
    route_b = (all(beats("physbrick_w4", "checked_vqa", policy) for policy in CONTROLS) and
               all(lower("physbrick_w4", key) for key in ("placements_per_part", "checks_per_part", "seconds")))
    return dict(gate=all(stability.values()) and standalone and (route_a or route_b),
                stability=all(stability.values()), stability_by_regime=stability,
                standalone=standalone, route_a=route_a, route_b=route_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert not (EVAL / "decision.json").exists(), "DEV evaluation already has a decision"
    cal_path = CAL / "decision.json"
    cal = read(cal_path)
    assert cal["gate"] and cal["results_sha256"] == fingerprint(CAL / "results.json")
    training = TRAIN / "decision.json"
    assert read(training)["gate"]
    arm, step = cal["best_dpop"]
    assert arm in ("dpop_eq", "dpop_mixed") and step in (75, 150)
    reference = require_reference()
    assert reference == read(training)["m_ref"]
    policies = {"base_ref": (None, None), "winner_sft_noeos": checked_adapter("winner_sft_noeos", step),
                "dpop_collision": checked_adapter("dpop_collision", step), "best_dpop": checked_adapter(arm, step)}
    adapter_files = [path / name for path, _ in policies.values() if path is not None
                     for name in ("adapter_config.json", "adapter_model.safetensors")]
    groups = {}
    for regime, (mode, width) in REGIMES.items():
        root = EVAL / regime
        register(root, DEV, {name: (mode, width) for name in policies}, reference, resume=args.resume,
                 extra_files=(training, cal_path, CAL / "results.json", *adapter_files))
        generate_interleaved(root, reference, policies, mode, width)
        gc.collect()
        torch.cuda.empty_cache()
        groups[regime] = score_regime(root, policies)
    arms = {regime: arm_summaries(group) for regime, group in groups.items()}
    comparisons = {regime: {f"best_dpop minus {control}": paired(group["best_dpop"], group[control])
                            for control in CONTROLS} for regime, group in groups.items()}
    pareto = paired(groups["physbrick_w1"]["best_dpop"], groups["physbrick_w4"]["base_ref"])
    verdict = decision_report(arms)
    verdict.update(best_dpop=[arm, step], calibration_sha256=fingerprint(cal_path))
    save(EVAL / "results.json", dict(m_ref=reference, best_dpop=[arm, step], arms=arms, paired=comparisons,
                                      direct_compute=pareto, runs=1600))
    verdict["results_sha256"] = fingerprint(EVAL / "results.json")
    body = ["# Stage 2.2d · Locked DEV evaluation",
            f"Calibration froze `{arm}` at step {step}. All four policies used merged inference and each policy ran "
            "on the 50 DEV families with both seeds in each regime. A fresh reference ran interleaved within each "
            "regime. The 95% intervals resample families and recompute ratios for every resample.",
            f"The DEV gate {'passed' if verdict['gate'] else 'failed'}. Stability "
            f"{'passed' if verdict['stability'] else 'failed'}, standalone learning "
            f"{'passed' if verdict['standalone'] else 'failed'}, width-one route A "
            f"{'passed' if verdict['route_a'] else 'failed'}, and width-four route B "
            f"{'passed' if verdict['route_b'] else 'failed'}. Confirmation stayed sealed."]
    for regime in REGIMES:
        body.extend([f"## {regime}",
                     table(arms[regime], ("second_piece", "checked_parts", "all_prefix_pass", "checked_vqa", "vqa",
                                          "siglip", "dino", "eos_rate", "mean_unique_complete_per_4",
                                          "pool_exhausted_count", "early_eos_le4_count")),
                     table(arms[regime], ("first_proposal_geom_pass", "first_proposal_eq_pass",
                                          "first_proposal_overall_pass", "placements", "checks", "draws",
                                          "model_calls", "decoder_seconds", "seconds", "placements_per_part",
                                          "checks_per_part", "draws_per_part", "wall_time_overrun")),
                     interval_table(comparisons[regime])])
    body.extend(["## Direct compute comparison", interval_table({"DPOP width one minus base width four": pareto})])
    (EVAL / "REPORT.md").write_text("\n\n".join(body) + "\n")
    save(EVAL / "decision.json", verdict)

    unit_tests = require_preflight()
    _, hashes = verify_inputs()
    assert hashes == read(TRAIN / "registration.json")["input_sha256"]
    for name in read(training)["arms"]:
        for update in (75, 150):
            checked_adapter(name, update)
    calibration = read(CAL / "results.json")["arms"]
    results = [*calibration.values(), *(row for regime in arms.values() for row in regime.values())]
    assert all(row["offline_replay_failure"]["numerator"] == 0 for row in results)
    wall_overruns = sum(int(row["wall_time_overrun"]["numerator"]) for row in results)
    save(OUT / "verification.json", dict(status="COMPLETED", all_unit_tests_passed=True, unit_tests=unit_tests,
         training_gate=True, calibration_gate=True, dev_gate=verdict["gate"], calibration_runs=600, dev_runs=1600,
         ledgers_recounted_within_count_ceilings=True, runs_over_wall_time_ceiling=wall_overruns,
         all_nonempty_endpoints_independently_replayed=True, all_input_and_adapter_hashes_verified=True,
         confirmation_access="NONE_IN_THIS_EXECUTION"))
    print(f"Stage 2.2d gate {'PASS' if verdict['gate'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()

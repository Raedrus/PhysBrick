"""Four-regime paired DEV comparison with a family-bootstrap compute gate."""
import argparse
from collections import Counter
import gc
from pathlib import Path

import numpy as np
import torch

from checked_io import save
from stage12_run import evaluate
from week2 import (ADAPTER, BASE, DEV, EVAL, FIT, LIMITS, WEEK1, fingerprint, load_model, read, recount, register,
                   require_reference, run_generation)

POLICIES = ("base_ref", "winner_sft", "collision_dpo", "physics_dpo", "physics_dpo_eq_only")
REGIMES = {"native_w1": ("native", 1), "native_w4": ("native", 4),
           "physbrick_w1": ("catalogue", 1), "physbrick_w4": ("catalogue", 4)}
TREATMENTS = ("physics_dpo", "physics_dpo_eq_only")
CONTROLS = ("base_ref", "winner_sft", "collision_dpo")


def first_proposals(record):
    menus = record["menus"]
    counts = Counter(attempts=0, geometry=0, equilibrium=0)
    native = iter(record["trace"])
    event = next(native, None)
    for i, menu in enumerate(menus):
        if menu["mode"] != "proposal_batch":
            continue
        slate = menu["draws"]
        if not slate:
            continue
        first = slate[0]
        detail = None
        if record["root_select"]:
            adjacent = menus[i + 1] if i + 1 < len(menus) else {}
            if adjacent.get("mode") == "native_first":
                assert adjacent["prefix"] == menu["prefix"]
                detail = next((row for row in adjacent["attempts"] if row.get("rank") == 1), None)
        elif not (first.get("eos") and menu["prefix"]):
            for rank, row in enumerate(slate, 1):
                if not row["complete"]:
                    continue
                assert event is not None and event["source"] == "native" and event["actions"] == [row["text"]]
                if rank == 1 and event["steps"]:
                    detail, = event["steps"]
                accepted = event["committed"]
                event = next(native, None)
                if accepted:
                    break
        if menu["prefix"] and first.get("eos") and detail is None:
            continue
        counts["attempts"] += 1
        if detail and detail.get("geometry") == "PASS":
            assert first["text"] == detail["action"]
            counts["geometry"] += 1
            counts["equilibrium"] += detail.get("load", {}).get("status") == "PASS"
    if not record["root_select"]:
        assert event is None
    return counts


def scored_records(root, visual_arm, *, proposal_metrics=True):
    records = {}
    for vis in read(root / "visual/endpoints.json"):
        if vis["arm"] != visual_arm:
            continue
        path = Path(vis["endpoint"])
        assert vis["endpoint_sha256"] == fingerprint(path)
        row = read(path)
        recount(row)
        audit = row["offline_audit"]["status"]
        verified = audit == "PASS"
        assert verified == vis["nominal"]
        checked = sum(s.get("load", {}).get("status") == "PASS" for s in row["replay"])
        scalar = {k: row[k] for k in ("placements", "checks", "draws", "model_calls", "decoder_seconds",
                                      "geometry_calls", "seconds")}
        scalar.update(second_piece=float(checked >= 2), checked_parts=checked, all_prefix_pass=float(verified),
                      checked_vqa=vis["checked_vqa"], eos_rate=float(verified and row["stop"] == "eos"),
                      vqa=vis["vqa"] or 0., siglip=vis["siglip"] or 0., dino=vis["dino"] or 0.,
                      offline_replay_failure=float(audit in {"FAIL", "UNKNOWN"}),
                      wall_time_overrun=float(row["seconds"] > LIMITS["seconds"]),
                      committed_retrieval=sum(e["committed"] and "donor" in e for e in row["trace"]))
        metrics = {k: (v, 1) for k, v in scalar.items()}
        metrics.update({f"{k}_per_part": (row[k], checked) for k in ("placements", "checks", "draws")})
        if proposal_metrics:
            first = first_proposals(row)
            metrics.update(first_proposal_geom_pass=(first["geometry"], first["attempts"]),
                           first_proposal_eq_pass=(first["equilibrium"], first["geometry"]),
                           first_proposal_overall_pass=(first["equilibrium"], first["attempts"]))
        key = (row["family"], row["seed"])
        assert key not in records
        records[key] = metrics
    assert len(records) == 100
    assert all(m == 2 for m in Counter(family for family, _ in records).values())
    return records


def totals(group, metric):
    return np.asarray([row[metric] for row in group.values()]).sum(0)


def summarize(group):
    result = {}
    for metric in next(iter(group.values())):
        n, d = totals(group, metric)
        result[metric] = dict(mean=float(n / d) if d else None, numerator=float(n), denominator=float(d))
    return result


def paired(left, right, metrics=None):
    assert left.keys() == right.keys()
    families = sorted({family for family, _ in left})
    keys = ((family, seed) for family in families for seed in (0, 1))
    assert set(keys) == left.keys()
    sample = np.random.default_rng(1208).integers(len(families), size=(10000, len(families)))
    row = {}
    for metric in metrics or next(iter(left.values())):
        arrays = [np.array([[group[family, seed][metric] for seed in (0, 1)]
                            for family in families]).sum(1) for group in (left, right)]
        sides = [stack[sample].sum(1) for stack in arrays]
        valid = (sides[0][:, 1] > 0) & (sides[1][:, 1] > 0)
        if not valid.any():
            continue
        bootstrap = sides[0][valid, 0] / sides[0][valid, 1] - sides[1][valid, 0] / sides[1][valid, 1]
        estimates = [stack[:, 0].sum() / stack[:, 1].sum() for stack in arrays]
        row[metric] = dict(delta=float(estimates[0] - estimates[1]),
                           interval=np.quantile(bootstrap, [.025, .975]).tolist(),
                           families=len(families), valid_resamples=int(valid.sum()))
    return row


def table(summary, metrics):
    result = ["| Arm | " + " | ".join(metrics) + " |",
              "|---|" + "---:|" * len(metrics)]
    for arm, values in summary.items():
        cells = ["Unavailable" if values[k]["mean"] is None else f"{values[k]['mean']:.4f}" for k in metrics]
        result.append("| " + " | ".join([arm, *cells]) + " |")
    return "\n".join(result)


def interval_table(comparisons):
    output = ["| Treatment minus control | Metric | Difference | 95% interval |",
              "|---|---|---:|---:|"]
    for label, metrics in comparisons.items():
        for key, result in metrics.items():
            lo, hi = result["interval"]
            output.append(f"| {label} | {key} | {result['delta']:.4f} | [{lo:.4f}, {hi:.4f}] |")
    return "\n".join(output)


def reused(reference, regime):
    if not regime.endswith("_w4"):
        return None
    if reference == "bricknet_sft":
        return BASE, f"base_{regime}"
    if regime == "native_w4":
        return WEEK1 / "stage12_root", "native"
    return WEEK1 / "stage13_collision_vs_load", "physbrick_expanded"


def evaluate_gate(summaries):
    def value(regime, policy, metric):
        return summaries[regime][policy][metric]["mean"]

    def above(regime, treatment, control, metric):
        left = value(regime, treatment, metric)
        right = value(regime, control, metric)
        return left is not None and right is not None and left > right

    best = max(TREATMENTS, key=lambda policy: (value("physbrick_w4", policy, "checked_vqa"),
                                               value("native_w1", policy, "checked_vqa")))
    stable = all(value(r, best, "all_prefix_pass") >= value(r, "base_ref", "all_prefix_pass") - .02
                 and value(r, best, "offline_replay_failure") == 0 for r in REGIMES)
    standalone_metrics = ("first_proposal_eq_pass", "checked_vqa")
    standalone = (
        all(above("native_w1", best, "base_ref", key) for key in standalone_metrics)
        and any(above("native_w1", best, "collision_dpo", key) for key in standalone_metrics)
    )
    efficient = (
        value("physbrick_w1", best, "checked_vqa") >= value("physbrick_w4", "base_ref", "checked_vqa") - .01
        and all(value("physbrick_w1", best, k) < value("physbrick_w4", "base_ref", k)
                for k in ("draws", "placements", "checks", "seconds"))
    )
    peak = (
        all(above("physbrick_w4", best, p, "checked_vqa") for p in CONTROLS)
        and all(above("physbrick_w4", "base_ref", best, k)
                for k in ("placements_per_part", "checks_per_part"))
    )
    return dict(best_phys=best, no_stability_loss=stable, standalone=standalone, width1_compute_pareto=efficient,
                width4_quality_and_efficiency=peak, gate=stable and standalone and (efficient or peak))


def report(reference, groups):
    summaries = {name: {arm: summarize(group) for arm, group in results.items()} for name, results in groups.items()}
    tables = {r: {f"{a} minus {b}": paired(g[a], g[b]) for a in TREATMENTS for b in CONTROLS}
              for r, g in groups.items()}
    compute = paired(groups["physbrick_w1"]["physics_dpo"], groups["physbrick_w4"]["base_ref"])
    gate = evaluate_gate(summaries)
    body = [
        "# Stage 2.3 · Paired DEV comparison",
        "Every regime uses 50 families and two seeds per policy. Fitted LoRA layers stay active during inference. "
        "First-proposal rates count incomplete build draws "
        "as failures and omit EOS decisions. The equilibrium rate uses geometry-passing first proposals as its "
        "denominator. The bootstrap resamples families and keeps both seeds, recomputing all ratios per resample.",
        f"`{gate['best_phys']}` was selected by width-four qualified VQA. "
        f"The Week 2 confirmation gate {'passed' if gate['gate'] else 'failed'}. "
        f"Stability {'passed' if gate['no_stability_loss'] else 'failed'}, standalone learning "
        f"{'passed' if gate['standalone'] else 'failed'}, and the full-inference criterion "
        f"{'passed' if gate['width1_compute_pareto'] or gate['width4_quality_and_efficiency'] else 'failed'}.",
    ]
    for regime in REGIMES:
        body.extend([f"## {regime}",
                     table(summaries[regime], ("second_piece", "checked_parts", "all_prefix_pass", "checked_vqa",
                                              "vqa", "siglip", "dino", "eos_rate")),
                     table(summaries[regime], ("first_proposal_geom_pass", "first_proposal_eq_pass",
                                              "first_proposal_overall_pass", "placements", "checks", "draws",
                                              "model_calls", "decoder_seconds", "seconds", "wall_time_overrun")),
                     table(summaries[regime], ("placements_per_part", "checks_per_part", "draws_per_part")),
                     interval_table(tables[regime])])
    body.extend(["## Direct width-one compute comparison",
                 interval_table({"Physics DPO width 1 minus base reference width 4": compute})])
    save(EVAL / "results.json", dict(m_ref=reference, arms=summaries, paired=tables, direct_compute=compute))
    with (EVAL / "REPORT.md").open("x") as stream:
        stream.write("\n\n".join(body) + "\n")
    save(EVAL / "decision.json", gate)
    print(gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert read(FIT / "decision.json")["gate"]
    if (EVAL / "decision.json").exists():
        raise FileExistsError(EVAL / "decision.json")
    reference = require_reference()
    new = {}
    for regime, config in REGIMES.items():
        new[regime] = {policy: config for policy in POLICIES if policy != "base_ref" or reused(reference, regime) is None}
        register(EVAL / regime, DEV, new[regime], reference, resume=args.resume,
                 extra_files=(BASE / "decision.json", FIT / "decision.json"))
    for policy in POLICIES:
        todo = [regime for regime in REGIMES if policy in new[regime] and len(list(
            (EVAL / regime / "memory_pilot" / policy).glob("*/*.json"))) < 100]
        if not todo:
            continue
        adapter = FIT / policy / "adapter" if policy != "base_ref" else None
        model, tokenizer = load_model(reference, adapter)
        source = adapter or (ADAPTER if reference == "ordinary_sft_merged" else None)
        weight_hash = fingerprint(source / "adapter_model.safetensors") if source else None
        if adapter:
            assert weight_hash == read(FIT / policy / "fit.json")["adapter_sha256"]
        for regime in todo:
            run_generation(EVAL / regime, model, tokenizer, {policy: REGIMES[regime]}, adapter=weight_hash)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    groups = {}
    for regime in REGIMES:
        root = EVAL / regime
        evaluate(root, new[regime])
        group = {policy: scored_records(root, policy) for policy in new[regime]}
        archived = reused(reference, regime)
        if archived:
            group["base_ref"] = scored_records(*archived)
        groups[regime] = group
    report(reference, groups)


if __name__ == "__main__":
    main()

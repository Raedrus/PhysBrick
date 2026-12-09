"""Fit the four registered 150-update DPOP and winner-SFT arms."""

import argparse
from math import cos, isfinite, pi
import random
from time import monotonic
from xml.etree import ElementTree

import torch

from checked_io import save
from stage22_train import (ANCHOR_WEIGHT, Balanced, SEED, input_fingerprints, make_lora,
                           pair_logps, read_anchors, read_pairs, references, score_examples, target_logps)
from stage22b_common import OUT, TRAIN, anchor_sampler, dpop_loss, sample_anchors
from week2 import (BASE, DEV, EXCLUSION, FIT, HARVEST, PROFILES, TABLE, decision, fingerprint,
                   jsonl, load_model, read, require_reference, tokenizer_only)

UPDATES = 150
CHECKPOINTS = (75, 150)
WARMUP = 20
LR = 1e-5
MIN_LR = 1e-6
BETA = .2
ARMS = {
    "winner_sft_noeos": (6, 6),
    "dpop_collision": (0, 12),
    "dpop_mixed": (6, 6),
    "dpop_eq": (12, 0),
}


def require_preflight():
    suite = ElementTree.parse(OUT / "preflight.xml").getroot().find("testsuite")
    expected = {"test_dpop_hinge_math", "test_no_eos_anchor_batch", "test_merged_lora_parity_and_speed",
                "test_one_step_lora_optimization"}
    outcomes = {case.attrib["name"]: not len(case) for case in suite.findall("testcase")}
    assert outcomes.keys() == expected and all(outcomes.values()), outcomes
    return outcomes


def verify_inputs():
    reference = require_reference()
    assert reference == "bricknet_sft"
    paths = input_fingerprints()
    cache_path = FIT / "ref_logps.json"
    cache = read(cache_path)
    assert (cache["m_ref"], cache["score_mode"], cache["inputs_sha256"], cache["reference_files"]) == (
        reference, "trimmed_single_sequence", paths, decision()["reference_files"])
    dataset = HARVEST / "dataset_summary.json"
    assert read(dataset)["gate"] and read(dataset)["m_ref"] == reference
    registration = read(BASE / "registration.json")["input_sha256"]
    for path in (TABLE, PROFILES, DEV):
        assert fingerprint(path) == registration[str(path)], path
    split = read(HARVEST / "family_split.json")
    denied = set(read(EXCLUSION)["family_ids"])
    train, val = set(split["train"]), set(split["val"])
    assert (len(train), len(val), len(denied)) == (1350, 150, 144)
    assert not (train & val or (train | val) & denied)
    for name, families in (("train", train), ("val", val)):
        for kind in ("pairs", "gt_rows"):
            assert all(row["family"] in families for row in jsonl(HARVEST / f"{name}_{kind}.jsonl"))
    paths.update({str(p): fingerprint(p) for p in (cache_path, dataset, TABLE, PROFILES, DEV, EXCLUSION,
                                                   HARVEST / "family_split.json")})
    return reference, paths


def rate(update):
    if update <= WARMUP:
        return LR * update / WARMUP
    progress = (update - WARMUP) / (UPDATES - WARMUP)
    return MIN_LR + .5 * (LR - MIN_LR) * (1 + cos(pi * progress))


def validate(model, val, ref, val_eos, pad, trained_types):
    model.eval()
    scores = pair_logps(model, val, pad)
    deltas = scores - ref
    margins = BETA * (deltas[:, 0] - deltas[:, 1])
    nll = -scores[:, 0] / torch.tensor([len(pair.positive.target) for pair in val])

    def group(mask):
        assert mask.any()
        return dict(pairs=int(mask.sum()), val_nll_pos=float(nll[mask].mean()),
                    val_delta_logp_pos=float(deltas[mask, 0].mean()),
                    pair_accuracy=float((margins[mask] > 0).float().mean()),
                    reward_margin=float(margins[mask].mean()))

    all_rows = torch.ones(len(val), dtype=torch.bool)
    result = group(all_rows)
    result["val_nll_gt_eos"] = float(-score_examples(model, val_eos, pad).mean())
    for kind in ("equilibrium", "geometry"):
        result[kind] = group(torch.tensor([pair.kind == kind for pair in val]))
    result["trained"] = group(torch.tensor([pair.kind in trained_types for pair in val]))
    return result


def adapter_hashes(directory):
    return {name: fingerprint(directory / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def gates(name, final, norms, types):
    checks = dict(finite_gradients=len(norms) == UPDATES and all(map(isfinite, norms)),
                  eos_nll=final["val_nll_gt_eos"] >= 2.)
    if name != "winner_sft_noeos":
        checks.update(pair_accuracy=all(final[kind]["pair_accuracy"] > .65 for kind in types),
                      trained_positive_nll=final["trained"]["val_nll_pos"] <= .42,
                      trained_positive_delta=final["trained"]["val_delta_logp_pos"] >= -1.)
    return checks


def fit_arm(reference, name, train, val, anchors, val_eos, train_refs, val_refs, registration):
    out = TRAIN / name
    if (out / "fit.json").is_file():
        fit = read(out / "fit.json")
        assert fit["registration"] == registration
        for step, hashes in fit["checkpoints"].items():
            assert hashes == adapter_hashes(out / step / "adapter")
        return fit

    model, tokenizer = load_model(reference)
    torch.manual_seed(SEED)
    model = make_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01)
    sources = [Balanced((pair.family, i) for i, pair in enumerate(train) if pair.kind == kind)
               for kind in ("equilibrium", "geometry")]
    anchor = anchor_sampler(anchors)
    types = [kind for kind, count in zip(("equilibrium", "geometry"), ARMS[name]) if count]
    train_refs = train_refs.to(model.device)
    pad = tokenizer.eos_token_id
    started = monotonic()
    initial = validate(model, val, val_refs, val_eos, pad, types)
    log, norms, checkpoints = [], [], {}
    for update in range(1, UPDATES + 1):
        model.train()
        indices = []
        for i, (source, count) in enumerate(zip(sources, ARMS[name])):
            indices.extend(source.draw(count, random.Random(SEED + (i + 1) * 1000 + update)))
        examples = [train[i].positive for i in indices] + sample_anchors(anchor, update)
        if name != "winner_sft_noeos":
            examples.extend(train[i].negative for i in indices)
        for group in optimizer.param_groups:
            group["lr"] = rate(update)
        optimizer.zero_grad(set_to_none=True)
        scores, sizes = target_logps(model, examples, pad)
        pos, lengths = scores[:12], sizes[:12]
        anchor_loss = -scores[12:16].sum() / sizes[12:16].sum()
        if name == "winner_sft_noeos":
            main_loss = -pos.sum() / lengths.sum()
        else:
            cached = train_refs[indices]
            main_loss = dpop_loss(pos, scores[16:], cached[:, 0], cached[:, 1], lengths)
        loss = main_loss + ANCHOR_WEIGHT * anchor_loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            save(out / "interrupted.json", dict(update=update, reason="NONFINITE_LOSS_OR_GRADIENT", log=log))
            raise RuntimeError(f"{name} failed at update {update} with nonfinite loss or gradient")
        norms.append(float(norm))
        optimizer.step()
        if update in CHECKPOINTS:
            label = f"step_{update:03d}"
            model.save_pretrained(out / label / "adapter")
            checkpoints[label] = adapter_hashes(out / label / "adapter")
        if update % 25 == 0:
            report = validate(model, val, val_refs, val_eos, pad, types)
            log.append(dict(update=update, grad_norm=norms[-1], train_loss=float(loss.detach()),
                            anchor_loss=float(anchor_loss.detach()), lr=rate(update), seconds=monotonic() - started,
                            checkpoints=dict(checkpoints), **report))
            save(out / "progress.json", dict(registration=registration, initial=initial, log=log, grad_norms=norms))
            print(f"{name} update={update} eq={report['equilibrium']['pair_accuracy']:.4f} "
                  f"geom={report['geometry']['pair_accuracy']:.4f} "
                  f"trained_nll={report['trained']['val_nll_pos']:.4f} "
                  f"trained_delta={report['trained']['val_delta_logp_pos']:.4f} "
                  f"eos_nll={report['val_nll_gt_eos']:.4f} seconds={log[-1]['seconds']:.1f}", flush=True)
    final = log[-1]
    verdict = gates(name, final, norms, types)
    fit = dict(name=name, registration=registration, initial=initial, log=log, final=final, grad_norms=norms,
               updates=UPDATES, checkpoints=checkpoints, trained_types=types, checks=verdict,
               sanity_pass=all(verdict.values()), seconds=monotonic() - started)
    save(out / "fit.json", fit)
    return fit


def finish(reference, fits):
    gate = all(fit["sanity_pass"] for fit in fits.values())
    rows = ["# Stage 2.2b · Positive-preserving DPO training", "",
            f"All four arms completed 150 updates. The training gate {'passed' if gate else 'failed'}. "
            "Pair accuracy uses the reference-adjusted margin. The displacement tests use validation examples "
            "from each arm’s trained pair types. GT EOS NLL uses 43 held-out labels and never enters the loss.", "",
            "| Arm | Equilibrium accuracy | Geometry accuracy | Trained positive NLL | Trained positive Δ logp | GT EOS NLL | Gate |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for name, fit in fits.items():
        final = fit["final"]
        verdict = "PASS" if fit["sanity_pass"] else ", ".join(k for k, value in fit["checks"].items() if not value)
        rows.append(f"| {name} | {final['equilibrium']['pair_accuracy']:.4f} | "
                    f"{final['geometry']['pair_accuracy']:.4f} | {final['trained']['val_nll_pos']:.4f} | "
                    f"{final['trained']['val_delta_logp_pos']:+.4f} | {final['val_nll_gt_eos']:.4f} | {verdict} |")
    (TRAIN / "REPORT.md").write_text("\n".join(rows) + "\n")
    save(TRAIN / "decision.json", dict(gate=gate, m_ref=reference, arms={
        name: {k: fit[k] for k in ("checks", "sanity_pass", "checkpoints", "final")} for name, fit in fits.items()}))
    print(f"Stage 2.2b gate {'PASS' if gate else 'FAIL'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed arms and restart an incomplete arm")
    args = parser.parse_args()
    test_results = require_preflight()
    reference, paths = verify_inputs()
    assert not (TRAIN / "decision.json").exists(), "Stage 2.2b already has a decision"
    registration = dict(input_sha256=paths, reference_files=decision()["reference_files"],
                        preflight_sha256=fingerprint(OUT / "preflight.xml"), unit_tests=test_results,
                        arms={name: list(counts) for name, counts in ARMS.items()},
                        updates=UPDATES, checkpoints=list(CHECKPOINTS), warmup=WARMUP, seed=SEED,
                        lr=LR, min_lr=MIN_LR, beta=BETA, lambda_dpop=5., lambda_nll=.1, anchor_weight=ANCHOR_WEIGHT)
    if (TRAIN / "registration.json").exists():
        assert args.resume and read(TRAIN / "registration.json") == registration
    else:
        save(TRAIN / "registration.json", registration)
    tok = tokenizer_only()
    train, val = [read_pairs(tok, HARVEST / f"{split}_pairs.jsonl") for split in ("train", "val")]
    anchors = read_anchors(tok, HARVEST / "train_gt_rows.jsonl")
    eos = [row for _, kind, row in read_anchors(tok, HARVEST / "val_gt_rows.jsonl") if kind == "gt_eos"]
    assert len(eos) == 43
    assert (FIT / "ref_logps.json").is_file()
    train_refs, val_refs = references(None, train, val, tok.eos_token_id, input_fingerprints())
    fits = {}
    for name in ARMS:
        print(f"Stage 2.2b running {name}", flush=True)
        fits[name] = fit_arm(reference, name, train, val, anchors, eos, train_refs, val_refs, registration)
        torch.cuda.empty_cache()
    finish(reference, fits)


if __name__ == "__main__":
    main()

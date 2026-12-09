"""Fit the three registered mid-strength arms after a negative saved-checkpoint screen."""

import argparse
from collections import Counter
import random
from time import monotonic

import torch

from checked_io import save
from stage22_train import ANCHOR_WEIGHT, Balanced, SEED, input_fingerprints, make_lora, read_anchors, read_pairs, references
from stage22b_common import anchor_sampler, dpop_loss, sample_anchors
from stage22b_train import adapter_hashes, gates, rate, require_preflight, validate, verify_inputs
from stage22_train import target_logps
from stage23b_screen import MID, SCREEN, run_screen
from week2 import FIT, HARVEST, fingerprint, jsonl, load_model, read, tokenizer_only

ARMS = {"dpop_collision_mid": (0, 0, 0, 12), "dpop_mixed_mid": (2, 2, 2, 6), "dpop_eq_mid": (3, 3, 6, 0)}


def depth_counts():
    return Counter(min(2, sum("|" in s for s in row["prefix"].splitlines()))
                   for row in jsonl(HARVEST / "train_pairs.jsonl") if row["bucket"] != "geom_floor_rescue")


def pools_for(train, path=None):
    rows = list(jsonl(path or HARVEST / "train_pairs.jsonl"))
    assert len(rows) == len(train)
    pools = [[] for _ in range(4)]
    for i, (row, pair) in enumerate(zip(rows, train, strict=True)):
        assert row["family"] == pair.family
        if pair.kind == "geometry":
            pools[3].append((pair.family, i))
            continue
        pools[2].append((pair.family, i))
        depth = sum("|" in s for s in row["prefix"].splitlines())
        if depth < 2:
            pools[depth].append((pair.family, i))
    return [Balanced(pool) for pool in pools]


def sample_stream(pools, arm, update):
    return sample_stream_counts(pools, ARMS[arm], update)


def sample_stream_counts(pools, counts, update):
    return [pool.draw(n, random.Random(SEED + (i + 1) * 1000 + update))
            for i, (n, pool) in enumerate(zip(counts, pools, strict=True))]


def fit(reference, arm, train, val, anchors, eos, cached, pools, registration, *, out_root=MID, counts=None):
    counts = ARMS[arm] if counts is None else counts
    out = out_root / arm
    path = out / "fit.json"
    if path.exists():
        data = read(path)
        assert data["registration"] == registration and data["checkpoint"] == adapter_hashes(out / "step_150/adapter")
        return data
    model, tokenizer = load_model(reference)
    torch.manual_seed(SEED)
    model = make_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=.01)
    trained = [kind for kind, use in (("equilibrium", any(counts[:3])), ("geometry", counts[3])) if use]
    train_refs = cached[0].to(model.device)
    anchor = anchor_sampler(anchors)
    pad = tokenizer.eos_token_id
    started = monotonic()
    initial = validate(model, val, cached[1], eos, pad, trained)
    log, norms = [], []
    for update in range(1, 151):
        model.train()
        indices = [i for stream in sample_stream_counts(pools, counts, update) for i in stream]
        assert len(indices) == 12
        examples = [train[i].positive for i in indices] + sample_anchors(anchor, update) + [train[i].negative for i in indices]
        lr = 1.5 * rate(update)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        scores, sizes = target_logps(model, examples, pad)
        refs = train_refs[indices]
        anchors_loss = -scores[12:16].sum() / sizes[12:16].sum()
        loss = dpop_loss(scores[:12], scores[16:], refs[:, 0], refs[:, 1], sizes[:12], lambda_dpop=1.5) + ANCHOR_WEIGHT * anchors_loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            save(out / "interrupted.json", dict(update=update, reason="NONFINITE_LOSS_OR_GRADIENT", log=log))
            raise RuntimeError(f"{arm} nonfinite update {update}")
        norms.append(float(norm))
        optimizer.step()
        if update % 25 == 0:
            log.append(dict(update=update, grad_norm=norms[-1], train_loss=float(loss.detach()), lr=lr,
                            seconds=monotonic() - started, **validate(model, val, cached[1], eos, pad, trained)))
            save(out / "progress.json", dict(initial=initial, log=log, norms=norms))
            print(arm, update, log[-1]["trained"], log[-1]["val_nll_gt_eos"], flush=True)
    model.save_pretrained(out / "step_150/adapter")
    final = log[-1]
    checks = gates(arm, final, norms, trained)
    data = dict(registration=registration, initial=initial, log=log, final=final, grad_norms=norms,
                checks=checks, gate=all(checks.values()), checkpoint=adapter_hashes(out / "step_150/adapter"))
    save(path, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if MID.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing mid-strength run")
    assert not read(SCREEN / "screen_decision.json")["gate"]
    require_preflight()
    from test_stage23b import require_stage23b_tests
    require_stage23b_tests()
    reference, hashes = verify_inputs()
    registration = dict(reference=reference, input_sha256=hashes, lambda_dpop=1.5, lr=1.5e-5, seed=SEED,
                        updates=150, sampler={name: list(counts) for name, counts in ARMS.items()})
    if (MID / "registration.json").is_file():
        assert read(MID / "registration.json") == registration
    else:
        save(MID / "registration.json", registration)
    tok = tokenizer_only()
    train, val = [read_pairs(tok, HARVEST / f"{split}_pairs.jsonl") for split in ("train", "val")]
    anchors = read_anchors(tok, HARVEST / "train_gt_rows.jsonl")
    eos = [ex for _, kind, ex in read_anchors(tok, HARVEST / "val_gt_rows.jsonl") if kind == "gt_eos"]
    assert len(eos) == 43 and (FIT / "ref_logps.json").is_file()
    refs = references(None, train, val, tok.eos_token_id, input_fingerprints())
    pools = pools_for(train)
    assert depth_counts() == {0: 398, 1: 530, 2: 844}
    results = {}
    for arm in ARMS:
        results[arm] = fit(reference, arm, train, val, anchors, eos, refs, pools, registration)
        torch.cuda.empty_cache()
    good = all(result["gate"] for result in results.values())
    save(MID / "training_decision.json", dict(gate=good, arms={arm: {
        k: result[k] for k in ("checks", "checkpoint", "final", "gate")} for arm, result in results.items()}))
    table = ["# Stage 2.3b · Conditional mid-strength fits", "",
             "| Arm | Equilibrium accuracy | Geometry accuracy | Trained NLL | Trained logp delta | EOS NLL | Gate |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for arm, row in results.items():
        last = row["final"]
        table.append(f"| {arm} | {last['equilibrium']['pair_accuracy']:.4f} | {last['geometry']['pair_accuracy']:.4f} | "
                     f"{last['trained']['val_nll_pos']:.4f} | {last['trained']['val_delta_logp_pos']:+.4f} | "
                     f"{last['val_nll_gt_eos']:.4f} | {'PASS' if row['gate'] else 'FAIL'} |")
    (MID / "TRAIN_REPORT.md").write_text("\n".join(table) + "\n")
    if not good:
        save(MID / "screen_decision.json", dict(gate=False, reason="training_sanity_gate", best_policy=None))
        return
    policies = {"base_ref": (None, None)}
    for arm, data in results.items():
        folder = MID / arm / "step_150/adapter"
        assert adapter_hashes(folder) == data["checkpoint"]
        policies[arm] = (folder, fingerprint(folder / "adapter_model.safetensors"))
    controls = {arm: "dpop_collision_mid" for arm in ("dpop_mixed_mid", "dpop_eq_mid")}
    run_screen(MID, policies, controls, {arm: 150 for arm in controls}, is_mid=True)


if __name__ == "__main__":
    main()

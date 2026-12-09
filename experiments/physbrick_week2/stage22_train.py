"""Matched LoRA winner SFT and DPO training on frozen Week 2 data."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from math import cos, pi
import random
from time import monotonic

from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F

from checked_io import save
from stage21_build_dataset import EQ, GEOM
from week2 import BASE, FIT, HARVEST, decision, fingerprint, jsonl, load_model, read, require_reference, token_ids

SEED = 20261209
UPDATES = 300
WARMUP = 30
LR = 2e-5
MIN_LR = 2e-6
BETA = .1
NLL_WEIGHT = .2
ANCHOR_WEIGHT = .25
ARMS = {
    "winner_sft": (6, 6),
    "collision_dpo": (0, 12),
    "physics_dpo": (6, 6),
    "physics_dpo_eq_only": (12, 0),
}
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class Example:
    prompt: tuple
    target: tuple


@dataclass(frozen=True)
class Pair:
    family: str
    kind: str
    positive: Example
    negative: Example


def example(tokenizer, row, text, eos=False):
    prompt, target = token_ids(tokenizer, row["caption"], row["prefix"], text, eos=eos)
    assert prompt and target
    return Example(tuple(prompt), tuple(target))


def read_pairs(tokenizer, path):
    data = []
    for row in jsonl(path):
        bucket = row["bucket"]
        assert bucket in EQ or bucket == GEOM
        data.append(Pair(row["family"], "equilibrium" if bucket in EQ else "geometry",
                         example(tokenizer, row, row["positive"]["action"]),
                         example(tokenizer, row, row["negative"]["action"])))
    return data


def read_anchors(tokenizer, path):
    return [(row["family"], row["kind"], example(tokenizer, row, row["target"], row["is_eos"]))
            for row in jsonl(path)]


def make_batch(examples, pad_id, device):
    width = max(len(ex.prompt) + len(ex.target) for ex in examples)
    inputs, labels, masks = [], [], []
    for ex in examples:
        length = len(ex.prompt) + len(ex.target)
        pad = width - length
        inputs.append([pad_id] * pad + list(ex.prompt + ex.target))
        labels.append([-100] * (pad + len(ex.prompt)) + list(ex.target))
        masks.append([0] * pad + [1] * length)
    ids = torch.tensor(inputs, device=device)
    labels = torch.tensor(labels, device=device)
    attention = torch.tensor(masks, device=device)
    positions = (attention.cumsum(1) - 1).clamp_min(0)
    return ids, labels, attention, positions


def target_logps(model, examples, pad_id):
    ids, labels, attention, positions = make_batch(examples, pad_id, model.device)
    # Shape-dependent BF16 rounding affected the padded batch score on this checkpoint.
    # Trim each row before forwarding so the cached and live target scores use the same sequence shape.
    scores = []
    for i, ex in enumerate(examples):
        start = ids.size(1) - len(ex.prompt) - len(ex.target)
        width = len(ex.target)
        row = slice(i, i + 1)
        logits = model(input_ids=ids[row, start:], attention_mask=attention[row, start:],
                       position_ids=positions[row, start:], use_cache=False,
                       logits_to_keep=width + 1).logits[0, :-1, :]
        target = labels[i, -width:]
        scores.append(-F.cross_entropy(logits.float(), target, reduction="sum"))
    return torch.stack(scores), (labels != -100).sum(1)


def dpo_loss(pos, neg, ref_pos, ref_neg, sizes):
    reward_margin = (pos - ref_pos) - (neg - ref_neg)
    losses = -F.logsigmoid(BETA * reward_margin)
    return losses.mean() + NLL_WEIGHT * (-pos / sizes).mean()


def make_lora(model):
    return get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
        target_modules=list(PROJECTIONS),
    ))


@torch.inference_mode()
def score_examples(model, examples, pad, batch_size=24):
    pieces = []
    for i in range(0, len(examples), batch_size):
        values, _ = target_logps(model, examples[i:i + batch_size], pad)
        pieces.append(values.cpu())
    return torch.cat(pieces)


def pair_logps(model, pairs, pad):
    examples = [ex for pair in pairs for ex in (pair.positive, pair.negative)]
    return score_examples(model, examples, pad).view(-1, 2)


def input_fingerprints():
    paths = [BASE / "decision.json"]
    paths.extend(HARVEST / f"{name}_{kind}.jsonl" for name in ("train", "val") for kind in ("pairs", "gt_rows"))
    result = {str(path): fingerprint(path) for path in paths}
    registered = read(HARVEST / "dataset_summary.json")["fingerprints"]
    assert all(result[str(path)] == registered[path.name] for path in paths[1:])
    return result


def references(model, train, val, pad, hashes):
    path = FIT / "ref_logps.json"
    common = dict(inputs_sha256=hashes, m_ref=decision()["m_ref"],
                  reference_files=decision()["reference_files"], score_mode="trimmed_single_sequence")
    if path.exists():
        result = read(path)
        assert all(result[key] == value for key, value in common.items())
    else:
        result = dict(common)
        for name, pairs in (("train", train), ("val", val)):
            values = pair_logps(model, pairs, pad)
            result[name] = dict(ref_logp_pos=values[:, 0].tolist(), ref_logp_neg=values[:, 1].tolist())
            print("reference", name, len(pairs), flush=True)
        save(path, result)
    banks = [torch.tensor([result[name]["ref_logp_pos"], result[name]["ref_logp_neg"]]).T.contiguous()
             for name in ("train", "val")]
    assert all(torch.isfinite(bank).all() for bank in banks)
    assert [len(bank) for bank in banks] == [len(train), len(val)]
    return banks


class Balanced:
    def __init__(self, items):
        self.by_family = defaultdict(list)
        for family, item in items:
            self.by_family[family].append(item)
        self.families = sorted(self.by_family)
        assert self.families

    def draw(self, count, rng):
        return [rng.choice(self.by_family[family]) for family in rng.choices(self.families, k=count)]


def rate(update):
    if update <= WARMUP:
        return LR * update / WARMUP
    progress = (update - WARMUP) / (UPDATES - WARMUP)
    return MIN_LR + .5 * (LR - MIN_LR) * (1 + cos(pi * progress))


def validate(model, val, val_refs, val_eos, pad):
    model.eval()
    scores = pair_logps(model, val, pad)
    margins = (scores - val_refs).diff(dim=1).neg().flatten()
    pos_sizes = torch.tensor([len(row.positive.target) for row in val])
    nll = -scores[:, 0] / pos_sizes
    result = {"val_nll_pos": float(nll.mean()), "val_nll_gt_eos": float(-score_examples(model, val_eos, pad).mean())}
    for kind in ("equilibrium", "geometry"):
        mask = torch.tensor([pair.kind == kind for pair in val])
        assert mask.any()
        result[kind] = dict(pairs=int(mask.sum()), dpo_loss=float(-F.logsigmoid(BETA * margins[mask]).mean()),
                            reward_margin=float(BETA * margins[mask].mean()),
                            pair_accuracy=float((margins[mask] > 0).float().mean()),
                            nll_pos=float(nll[mask].mean()))
    return result


def fit_arm(reference, name, train, val, anchors, val_eos, train_refs, val_refs, hashes):
    out = FIT / name
    if (out / "fit.json").is_file():
        result = read(out / "fit.json")
        assert result["inputs_sha256"] == hashes and result["updates"] == UPDATES
        assert result["adapter_sha256"] == fingerprint(out / "adapter/adapter_model.safetensors")
        return result
    out.mkdir(exist_ok=True)
    model, tokenizer = load_model(reference)
    torch.manual_seed(SEED)
    model = make_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01)
    train_refs = train_refs.to(model.device)
    pad = tokenizer.eos_token_id
    equilibrium = Balanced((pair.family, i) for i, pair in enumerate(train) if pair.kind == "equilibrium")
    geometry = Balanced((pair.family, i) for i, pair in enumerate(train) if pair.kind == "geometry")
    source_steps = Balanced((family, ex) for family, kind, ex in anchors if kind == "gt_step")
    source_eos = Balanced((family, ex) for family, kind, ex in anchors if kind == "gt_eos")
    started = monotonic()
    initial = validate(model, val, val_refs, val_eos, pad)
    log, norms = [], []
    n_equilibrium, n_geometry = ARMS[name]
    for update in range(1, UPDATES + 1):
        model.train()
        anchor_rng = random.Random(SEED + update)
        same_anchors = source_steps.draw(2, anchor_rng) + source_eos.draw(2, anchor_rng)
        indices = (equilibrium.draw(n_equilibrium, random.Random(SEED + 1000 + update)) +
                   geometry.draw(n_geometry, random.Random(SEED + 2000 + update)))
        positives = [train[i].positive for i in indices]
        examples = positives + same_anchors
        if name != "winner_sft":
            examples += [train[i].negative for i in indices]
        for group in optimizer.param_groups:
            group["lr"] = rate(update)
        optimizer.zero_grad(set_to_none=True)
        logps, sizes = target_logps(model, examples, pad)
        pos, n_pos = logps[:12], sizes[:12]
        anchor = -logps[12:16].sum() / sizes[12:16].sum()
        if name == "winner_sft":
            main = -pos.sum() / n_pos.sum()
        else:
            refs = train_refs[indices]
            main = dpo_loss(pos, logps[16:], refs[:, 0], refs[:, 1], n_pos)
        loss = main + ANCHOR_WEIGHT * anchor
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            save(out / "interrupted.json", dict(update=update, reason="NONFINITE_LOSS_OR_GRADIENT", validated=log))
            raise SystemExit(f"Nonfinite training update in {name} at {update}")
        norms.append(float(norm))
        optimizer.step()
        if update % 25 == 0:
            check = validate(model, val, val_refs, val_eos, pad)
            log.append(dict(update=update, train_loss=float(loss.detach()), anchor_loss=float(anchor.detach()),
                            grad_norm=norms[-1], lr=rate(update), seconds=monotonic() - started, **check))
            save(out / "progress.json", dict(initial=initial, log=log, inputs_sha256=hashes))
            print(name, log[-1], flush=True)
    model.save_pretrained(out / "adapter")
    final = log[-1]
    trained_types = (["equilibrium"] if n_equilibrium else []) + (["geometry"] if n_geometry else [])
    accuracy_pass = all(final[kind]["pair_accuracy"] > .65 for kind in trained_types)
    nll_pass = final["val_nll_pos"] < 2 * initial["val_nll_pos"]
    result = dict(name=name, initial=initial, final=final, log=log, grad_norms=norms, updates=UPDATES,
                  inputs_sha256=hashes, adapter_sha256=fingerprint(out / "adapter/adapter_model.safetensors"),
                  seconds=monotonic() - started, trained_types=trained_types,
                  sanity_pass=(name == "winner_sft" or (accuracy_pass and nll_pass)))
    save(out / "fit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert read(HARVEST / "dataset_summary.json")["gate"]
    assert read(FIT / "unit_tests.json")["passed"] == 4
    if (FIT / "decision.json").exists():
        raise FileExistsError(FIT / "decision.json")
    if not args.resume and (FIT / "ref_logps.json").exists():
        raise FileExistsError("Use --resume to reuse completed fits")
    reference = require_reference()
    hashes = input_fingerprints()
    model, tokenizer = load_model(reference)
    train = read_pairs(tokenizer, HARVEST / "train_pairs.jsonl")
    val = read_pairs(tokenizer, HARVEST / "val_pairs.jsonl")
    anchors = read_anchors(tokenizer, HARVEST / "train_gt_rows.jsonl")
    val_eos = [ex for _, kind, ex in read_anchors(tokenizer, HARVEST / "val_gt_rows.jsonl") if kind == "gt_eos"]
    assert val_eos
    train_refs, val_refs = references(model, train, val, tokenizer.eos_token_id, hashes)
    del model
    torch.cuda.empty_cache()
    results = {}
    for name in ARMS:
        results[name] = fit_arm(reference, name, train, val, anchors, val_eos, train_refs, val_refs, hashes)
        torch.cuda.empty_cache()
    gate = all(result["sanity_pass"] for result in results.values())
    lines = [
        "# Stage 2.2 · Matched LoRA sanity gate",
        f"All four arms completed {UPDATES} updates with matched initialization, optimizer, schedule and GT/EOS anchors. "
        "Pair accuracy uses the reference-adjusted chosen–rejected reward margin. "
        "All arms trim padding before each sequence forward to match frozen and trainable BF16 score shapes. "
        "The losses still combine the full 16-item update batch.",
        "| Arm | Equilibrium accuracy | Geometry accuracy | Initial positive NLL | Final positive NLL | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, result in results.items():
        final = result["final"]
        verdict = "SFT control" if name == "winner_sft" else "PASS" if result["sanity_pass"] else "FAIL"
        lines.append(f"| {name} | {final['equilibrium']['pair_accuracy']:.4f} | "
                     f"{final['geometry']['pair_accuracy']:.4f} | {result['initial']['val_nll_pos']:.4f} | "
                     f"{final['val_nll_pos']:.4f} | {verdict} |")
    with (FIT / "REPORT.md").open("x") as stream:
        stream.write("\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:]) +
                     f"\n\nThe Stage 2.2 gate {'passed' if gate else 'failed'}.\n")
    save(FIT / "decision.json", dict(gate=gate, m_ref=reference,
         arms={name: dict(sanity_pass=row["sanity_pass"], adapter_sha256=row["adapter_sha256"],
                          final=row["final"], initial=row["initial"]) for name, row in results.items()}))
    if not gate:
        raise SystemExit("Stage 2.2 sanity gate failed. DEV evaluation is blocked.")


if __name__ == "__main__":
    main()

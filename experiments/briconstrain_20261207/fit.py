"""Fit matched native continuation adapters on paired source families."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import monotonic

import bricknet
from bricknet.graph import sample_tree
from bricknet.tree import serialize_tree
import numpy as np
import torch
from peft import LoraConfig, get_peft_model

from attachments import BASE, FAMILY_FILE, REG, exclusions, graphs
from checked_io import save
from common import decoder
from controller import replay
from procedure_model import steps
from qualify import frames

VERIFIED = BASE / "framed_experience/verified" / "fit"
ARM_NAMES = ("ordinary", "checked")
SEED = 10712


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(out):
    dest = out / "training_examples.json"
    if dest.exists():
        raise FileExistsError(dest)
    protected, _ = exclusions()
    scheduled = set()
    for path in (out / "dev_cohort.json", out / "supplied/schedule.json"):
        if path.is_file():
            scheduled.update(r["family"] for r in json.loads(path.read_text())["cases"])
    registry = {r["group_id"]: r for r in map(json.loads, FAMILY_FILE.open())}
    bank = json.loads((VERIFIED / "bank.json").read_text())
    by_family = defaultdict(list)
    for row in map(json.loads, (VERIFIED / "adapter_rows.jsonl").open()):
        by_family[row["family"]].append(row)
    available = set(by_family)
    assert available == {r["family"] for r in bank}
    assert not available & (protected | scheduled)
    assert all(registry[f]["development_split"] == "TRAIN" for f in available)
    with np.load(REG / "derived_graphs.npz") as archive:
        arrays = {k: archive[k] for k in archive.files}
    output, screening = [], Counter()
    for row, source in graphs((registry[f] for f in sorted(available)), arrays):
        family = row["group_id"]
        proposals = by_family[family]
        verified = proposals[0]["program"]
        if any(r["program"] != verified for r in proposals):
            raise ValueError(f"Distinct native programs for {family}")
        try:
            ordinary = serialize_tree(sample_tree(source, method="bfs"))
        except (KeyError, ValueError, IndexError):
            screening["source_serialization"] += 1
            continue
        if bricknet.parse_sample(ordinary).error:
            screening["source_parse"] += 1
            continue
        verified_steps = steps(verified)
        ordinary_steps = steps(ordinary)
        if len(verified_steps) != len(ordinary_steps) or len(verified_steps) < 3:
            screening["source_size"] += 1
            continue
        qualified = None
        for direction, transform in frames().items():
            state, receipts = replay(verified, transform)
            if state is not None and state.depth == len(verified_steps):
                qualified = direction
                break
        if qualified is None:
            screening["nominal_replay"] += 1
            continue
        for offset in (0, max(1, (len(verified_steps) - 2) // 2), len(verified_steps) - 2):
            for example in proposals:
                pair = {}
                for arm, path in zip(ARM_NAMES, (ordinary_steps, verified_steps)):
                    pair[arm] = dict(prefix="".join(path[:offset]), target="".join(path[offset:offset + 2]))
                output.append(dict(family=family, caption=example["caption"], offset=offset,
                                   root_direction=qualified, **pair))
        screening["qualified"] += 1
    if not output:
        raise RuntimeError(f"No paired training corpus: {screening}")
    save(dest, dict(screening=screening, source_scope_hash=hash_file(VERIFIED.parent / "scope.json"),
                    examples=output))
    print(screening, len(output), flush=True)


def fit(out, arm, updates):
    corpus = out / "training_examples.json"
    folder = out / "adapters" / arm
    if (folder / "fit.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads(corpus.read_text())["examples"]
    model, tok = decoder()
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0, task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])).train()
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    families = defaultdict(list)
    for row in rows:
        data = row[arm]
        prefix = encode(data["prefix"])
        path = encode(data["prefix"] + data["target"])
        if path[:len(prefix)] != prefix:
            raise ValueError("Token boundary at the installed prefix is unstable")
        ids = encode(row["caption"]) + encode("\n") + path
        labels = [-100] * (len(ids) - len(path) + len(prefix)) + path[len(prefix):]
        families[row["family"]].append((ids, labels))
    rng = random.Random(SEED)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    progress = []
    tokens = 0
    start = monotonic()
    for update in range(updates):
        batch = [rng.choice(families[f]) for f in rng.choices(sorted(families), k=8)]
        width = max(len(ids) for ids, _ in batch)
        ids = torch.tensor([a + [tok.eos_token_id] * (width-len(a)) for a, _ in batch], device=model.device)
        labels = torch.tensor([b + [-100] * (width-len(b)) for _, b in batch], device=model.device)
        attention = torch.tensor([[1] * len(a) + [0] * (width-len(a)) for a, _ in batch], device=model.device)
        tokens += int((labels != -100).sum())
        opt.zero_grad(set_to_none=True)
        loss = model(ids, attention_mask=attention, labels=labels, use_cache=False).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradient")
        opt.step()
        progress.append(float(loss.detach()))
    model.save_pretrained(folder / "adapter")
    save(folder / "fit.json", dict(arm=arm, seed=SEED, updates=updates, families=len(families), rows=len(rows),
         target_tokens=tokens, loss=progress, seconds=monotonic()-start, corpus=hash_file(corpus),
         adapter=hash_file(folder / "adapter/adapter_model.safetensors")))
    print(arm, updates, tokens, progress[0], progress[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", *ARM_NAMES))
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=48)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out)
    else:
        fit(args.out, args.stage, args.updates)

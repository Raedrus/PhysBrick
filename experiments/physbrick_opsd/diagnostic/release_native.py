"""Collect one stock BrickNet draw per manifest case and seed, preserving terminal tokens."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from transformers import MaxTimeCriteria, StoppingCriteriaList

from e2brick_plus.opsd.models import MODEL_PRESETS, _resolve_repo_path, load_base_model
from e2brick_plus.opsd.prompts import build_prompt_ids


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def native_draw(model, tokenizer, prompt, seed, budget, eos_ids, guard=None):
    torch.manual_seed(seed)
    inputs = torch.tensor([prompt], device=model.device)
    started = monotonic()
    criteria = [MaxTimeCriteria(budget["seconds"])]
    if guard is not None:
        criteria.append(guard)
    sequences = model.generate(
        inputs, attention_mask=torch.ones_like(inputs), do_sample=True,
        temperature=budget["temperature"], top_k=budget["top_k"], top_p=budget["top_p"],
        max_new_tokens=budget["max_new_tokens"], eos_token_id=eos_ids,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=StoppingCriteriaList(criteria),
    )
    ids = sequences[0, len(prompt):].tolist()
    terminal = ids[-1] if ids else None
    text = tokenizer.decode(ids, skip_special_tokens=True)
    seconds = monotonic() - started
    stop = "eos" if terminal in eos_ids else "token_cap" if len(ids) == budget["max_new_tokens"] else "timeout"
    if guard is not None:
        guard.observe(text, final=True)
        if guard.stop is not None:
            stop = guard.stop
        seconds = max(0.0, seconds - guard.inline_seconds)
    return {"text": text, "token_ids": ids,
            "native_tokens": len(ids), "raw_end_token_id": terminal, "stop_reason": stop,
            "model_seconds": seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    output = args.protocol.parent / "native"
    preset = MODEL_PRESETS["4b"]
    paths = [_resolve_repo_path(repo).resolve() for repo in (preset["base_repo"], *preset["adapters"])]
    assert paths == [Path(row["path"]).resolve() for row in protocol["checkpoint"]["merge_order"]]
    pending = [(case, seed, output / f"{case['id']}_s{seed}.json")
               for case in protocol["cases"] for seed in case["seeds"]]
    pending = [item for item in pending if not item[2].exists()]
    if not pending:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_base_model("4b")
    eos_ids = protocol["checkpoint"]["generation_eos_token_ids"]
    assert model.generation_config.eos_token_id == eos_ids
    budget = dict(protocol["budgets"]["native"])
    budget["seconds"] = budget["wall_seconds_after_model_load"]
    for case, seed, path in pending:
        prompt = build_prompt_ids(tokenizer, case["caption"], None, "")
        assert len(prompt) + budget["max_new_tokens"] <= protocol["checkpoint"]["configured_context_tokens"]
        row = native_draw(model, tokenizer, prompt, seed, budget, eos_ids)
        row.update(case_id=case["id"], seed=seed, prompt_tokens=len(prompt))
        write_json(path, row)
        print(case["id"], seed, row["native_tokens"], row["stop_reason"], round(row["model_seconds"], 2), flush=True)


if __name__ == "__main__":
    main()

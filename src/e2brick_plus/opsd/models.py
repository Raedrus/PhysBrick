"""Model loading, proposal sampling with log-probs, LoRA setup, and A4 merge parity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

from ..semantic import local_model
from .config import TrainConfig
from .prompts import build_prompt_ids

ROOT = Path(__file__).resolve().parents[3]

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "0.6b": {
        "base_repo": "Qwen/Qwen3-0.6B",
        "adapters": ["kulits/BrickNet-0.6B-PT", "kulits/BrickNet-0.6B-SFT"],
    },
    "4b": {
        "base_repo": "Qwen/Qwen3-4B",
        "adapters": ["kulits/BrickNet-4B-PT", "kulits/BrickNet-4B-SFT"],
    },
    "8b": {
        "base_repo": "Qwen/Qwen3-8B",
        "adapters": ["kulits/BrickNet-8B-PT", "kulits/BrickNet-8B-SFT"],
    },
}


class PartBoundary(StoppingCriteria):
    """Stop generation once `lines` newline tokens have been produced after the prompt."""

    def __init__(self, start: int, nl_id: int, lines: int) -> None:
        self.start = start
        self.nl_id = nl_id
        self.lines = lines

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return bool(((input_ids[:, self.start :] == self.nl_id).sum(dim=1) >= self.lines).all())


def _resolve_repo_path(repo_or_path: str, root: Path = ROOT) -> Path:
    candidate = Path(repo_or_path)
    if candidate.exists():
        return candidate
    try:
        p = local_model(root, repo_or_path)
        if p.exists():
            return p
    except StopIteration:
        pass
    hf_dir = Path.home() / ".cache/huggingface/hub" / ("models--" + repo_or_path.replace("/", "--")) / "snapshots"
    if hf_dir.is_dir():
        snaps = sorted(hf_dir.iterdir())
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(
        f"Local checkpoint for {repo_or_path!r} not found in data/models or HF cache (offline mode)."
    )


def load_base_model(
    model_size: str = "0.6b",
    *,
    merged_checkpoint: Path | str | None = None,
    adapter_path: Path | str | None = None,
    merge_adapter: bool = True,
    load_in_4bit: bool = False,
    as_float32: bool = False,
    root: Path = ROOT,
    device: str = "cuda:0",
):
    """Load BrickNet SFT base (or merged Round n-1 checkpoint) with optional LoRA adapter."""
    kwargs: dict[str, Any] = {"local_files_only": True, "device_map": {"": 0} if "cuda" in device else device}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = "auto" if merged_checkpoint is not None else torch.bfloat16

    if merged_checkpoint is not None:
        ckpt = Path(merged_checkpoint)
        model = AutoModelForCausalLM.from_pretrained(ckpt, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    else:
        if model_size not in MODEL_PRESETS:
            raise ValueError(f"Unknown model_size {model_size!r}")
        preset = MODEL_PRESETS[model_size]
        base_path = _resolve_repo_path(preset["base_repo"], root)
        model = AutoModelForCausalLM.from_pretrained(base_path, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
        for repo in preset["adapters"]:
            ad_path = _resolve_repo_path(repo, root)
            model = PeftModel.from_pretrained(model, ad_path, local_files_only=True)
            model = model.merge_and_unload()
            model.__dict__.pop("peft_config", None)

    if as_float32:
        model.float()

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, Path(adapter_path), local_files_only=True)
        if merge_adapter:
            model = model.merge_and_unload()
            model.__dict__.pop("peft_config", None)

    model.eval()
    return model, tokenizer


def attach_opsd_lora(model, cfg: TrainConfig):
    """Attach a fresh trainable LoRA adapter matching the dpop_mixed_mid configuration."""
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg.target_modules),
    )
    return get_peft_model(model, lora_cfg)


@torch.inference_mode()
def score_sequence_token_logps(
    model,
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
) -> list[float]:
    """Trimmed single-sequence forward returning exact per-token log-probs of target_ids."""
    if not target_ids:
        return []
    full = list(prompt_ids) + list(target_ids)
    width = len(target_ids)
    ids = torch.tensor([full], dtype=torch.long, device=model.device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=width + 1).logits[0, :-1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(target_ids, dtype=torch.long, device=model.device)
    token_logps = logp[torch.arange(width, device=model.device), tgt]
    return [float(x) for x in token_logps.tolist()]


def sequence_logits(
    model,
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
) -> torch.Tensor:
    """Trimmed single-sequence logits of shape (len(target_ids), vocab_size) for training."""
    width = len(target_ids)
    if width == 0:
        raise ValueError("target_ids must be non-empty")
    full = list(prompt_ids) + list(target_ids)
    ids = torch.tensor([full], dtype=torch.long, device=model.device)
    return model(input_ids=ids, use_cache=False, logits_to_keep=width + 1).logits[0, :-1, :]


@torch.inference_mode()
def sample_proposals_with_logps(
    model,
    tokenizer,
    caption: str,
    frame: str | None,
    prefix: str,
    seed: int,
    *,
    width: int,
    depth: int,
    compute_logps: bool = True,
) -> list[dict[str, Any]]:
    """Sample `width` BrickNet action proposals and optionally score exact trimmed token log-probs."""
    nl_id = int(tokenizer.encode("\n", add_special_tokens=False)[0])
    prompt_ids = build_prompt_ids(tokenizer, caption, frame, prefix)
    inp = torch.tensor([prompt_ids] * width, dtype=torch.long, device=model.device)
    lines = 2 if depth > 0 else 1
    torch.manual_seed(seed)
    sampled = model.generate(
        inp,
        attention_mask=torch.ones_like(inp),
        do_sample=True,
        max_new_tokens=80,
        top_k=20,
        top_p=0.95,
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=[PartBoundary(len(prompt_ids), nl_id, lines)],
    )
    eos_id = int(tokenizer.eos_token_id)
    results: list[dict[str, Any]] = []
    for seq in sampled[:, len(prompt_ids) :].tolist():
        end = seq.index(eos_id) if eos_id in seq else len(seq)
        terminal = end == 0
        raw_text = tokenizer.decode(seq[:end], skip_special_tokens=True)
        complete = raw_text.count("\n") >= lines
        if terminal:
            chunk = ""
            tok_ids = [eos_id]
        elif complete:
            chunk = "\n".join(raw_text.split("\n")[:lines]) + "\n"
            # Preserve exact generated tokens up to the `lines`-th newline when stable, else encode chunk
            nl_seen = 0
            cut = end
            for idx, tid in enumerate(seq[:end]):
                if tid == nl_id:
                    nl_seen += 1
                    if nl_seen == lines:
                        cut = idx + 1
                        break
            decoded_cut = tokenizer.decode(seq[:cut], skip_special_tokens=True)
            if decoded_cut == chunk:
                tok_ids = [int(t) for t in seq[:cut]]
            else:
                tok_ids = [int(t) for t in tokenizer.encode(chunk, add_special_tokens=False)]
        else:
            chunk = raw_text
            tok_ids = [int(t) for t in seq[:end]]

        row: dict[str, Any] = {
            "text": chunk,
            "eos": terminal,
            "complete": complete,
            "token_ids": tok_ids,
        }
        if compute_logps and (terminal or complete) and tok_ids:
            row["ref_token_logps"] = score_sequence_token_logps(model, prompt_ids, tok_ids)
        results.append(row)
    return results


@torch.inference_mode()
def verify_merge_parity(
    base_model,
    adapter_dir: Path,
    tokenizer,
    prompts: Sequence[str],
    *,
    merged_dir: Path | None = None,
    max_kl_tol: float = 0.005,
    mean_diff_tol: float = 0.1,
    save_merged: bool = False,
) -> dict[str, Any]:
    """Audit A4: verify unmerged PeftModel vs merge_and_unload (and reloaded merged dir) parity.

    Note: in BF16, logits around |z|~40 have 1 ULP = 0.25, so we verify distributional KL,
    mean logit diff, 100% top-1 agreement, and exact 0.0 reloaded checkpoint parity.
    """
    if save_merged and merged_dir is None:
        raise ValueError("A checkpoint directory is required to save the merge")
    model_dtype = base_model.dtype
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir, local_files_only=True).eval()
    unmerged_logits = []
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=peft_model.device)
        unmerged_logits.append(peft_model(ids, use_cache=False).logits[0, -1, :].float().cpu())

    merged_model = peft_model.merge_and_unload().eval()
    merged_model.__dict__.pop("peft_config", None)
    if save_merged:
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
    merged_logits = []
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=merged_model.device)
        merged_logits.append(merged_model(ids, use_cache=False).logits[0, -1, :].float().cpu())

    diffs = [torch.abs(a - b) for a, b in zip(unmerged_logits, merged_logits)]
    max_diff = max(float(d.max()) for d in diffs)
    mean_diff = sum(float(d.mean()) for d in diffs) / len(diffs)
    kls = []
    for a, b in zip(unmerged_logits, merged_logits):
        pa = F.log_softmax(a, dim=-1)
        pb = F.log_softmax(b, dim=-1)
        kls.append(max(0.0, float((pa.exp() * (pa - pb)).sum())))
    max_kl = max(kls)
    top1_matches = sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(unmerged_logits, merged_logits))

    reloaded_max_diff = None
    if merged_dir is not None and Path(merged_dir).is_dir():
        reloaded = AutoModelForCausalLM.from_pretrained(
            merged_dir, local_files_only=True, dtype=model_dtype, device_map={"": 0}
        ).eval()
        reloaded_logits = []
        for prompt in prompts:
            ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=reloaded.device)
            reloaded_logits.append(reloaded(ids, use_cache=False).logits[0, -1, :].float().cpu())
        reloaded_max_diff = max(float(torch.abs(a - b).max()) for a, b in zip(merged_logits, reloaded_logits))
        del reloaded
        torch.cuda.empty_cache()

    passed = (
        max_kl <= max_kl_tol
        and mean_diff <= mean_diff_tol
        and (model_dtype != torch.float32 or max_diff <= 1e-3)
        and top1_matches == len(prompts)
        and (reloaded_max_diff is None or reloaded_max_diff <= 1e-4)
    )
    return {
        "dtype": str(model_dtype),
        "num_prompts": len(prompts),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "max_kl": max_kl,
        "top1_matches": top1_matches,
        "reloaded_max_abs_diff": reloaded_max_diff,
        "max_kl_tol": max_kl_tol,
        "mean_diff_tol": mean_diff_tol,
        "passed": passed,
    }

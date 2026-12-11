"""On-policy self-distillation LoRA trainer and matched baselines (Pages 4-7)."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .config import RewardConfig, TrainConfig
from .models import attach_opsd_lora, load_base_model, sequence_logits, verify_merge_parity
from .prompts import build_prompt_ids, encode_action_ids, stable_boundary
from .release_supervision import RELEASE_SCHEMA_V1, paired_advantages, release_prompt_ids
from .rewards import lookahead_interrupted
from .teacher import CheckedMove, TeacherTrie, build_teacher_trie, per_token_reverse_kl


@dataclass(frozen=True)
class StepSample:
    """One recorded rollout state with checked moves and its offline TeacherTrie."""

    family: str
    caption: str
    frame: str | None
    prefix: str
    prompt_ids: tuple[int, ...]
    moves: tuple[CheckedMove, ...]
    trie: TeacherTrie
    hint_prompt_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GTStep:
    """One verified ground-truth human build step for the optional NLL anchor."""

    family: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


class FamilyBalancedSampler:
    """Draw items uniformly across families so no single family dominates training."""

    def __init__(self, items: Sequence[tuple[str, Any]]) -> None:
        self.by_family: dict[str, list[Any]] = defaultdict(list)
        for family, item in items:
            self.by_family[family].append(item)
        self.families = sorted(self.by_family)
        if not self.families:
            raise ValueError("FamilyBalancedSampler requires at least one item")

    def draw(self, count: int, rng: random.Random) -> list[Any]:
        return [rng.choice(self.by_family[fam]) for fam in rng.choices(self.families, k=count)]


def _lr_for_step(step: int, cfg: TrainConfig) -> float:
    if step <= cfg.warmup_updates:
        return cfg.lr * step / max(1, cfg.warmup_updates)
    progress = (step - cfg.warmup_updates) / max(1, cfg.updates_per_round - cfg.warmup_updates)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def load_step_samples(
    jsonl_path: Path | str,
    tokenizer,
    reward_cfg: RewardConfig,
    *,
    require_signal: bool = True,
    with_hints: bool = False,
    release_visual_weight: float = 0.0,
) -> list[StepSample]:
    """Load recorded rollout steps and build each state's offline TeacherTrie."""
    if not math.isfinite(release_visual_weight) or release_visual_weight < 0:
        raise ValueError("release_visual_weight must be finite and non-negative")
    samples: list[StepSample] = []
    with Path(jsonl_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            caption = row["caption"]
            frame = row.get("frame")
            prefix = row.get("prefix", "")
            prompt_ids = row.get("prompt_ids")
            advantages = {}
            tried_moves = row.get("tried_moves", [])
            release = row.get("release_supervision")
            if release is not None:
                if release.get("schema") != RELEASE_SCHEMA_V1:
                    raise ValueError("Unsupported release supervision schema")
                if with_hints:
                    raise ValueError("Release-conditioned rows do not have audited in-context hints")
                expected = release_prompt_ids(tokenizer, caption, frame, release["release_frame"], prefix)
                if prompt_ids and list(prompt_ids) != expected:
                    raise ValueError("Release-conditioned prompt does not match the collector prompt")
                prompt_ids = expected
                advantages = paired_advantages(tried_moves, release["continuation_seeds"], release.get("preferences", []))
            if not prompt_ids:
                prompt_ids = build_prompt_ids(tokenizer, caption, frame, prefix)

            checked_moves: list[CheckedMove] = []
            safe_texts: list[str] = []
            for m in tried_moves:
                is_eos = bool(m.get("is_eos", False))
                action = m.get("action", "")
                if not is_eos and prefix and not stable_boundary(tokenizer, prefix, action):
                    continue
                toks = m.get("token_ids")
                if not toks:
                    toks = encode_action_ids(tokenizer, action, is_eos=is_eos)
                logps = m.get("ref_token_logps")
                if not logps or len(logps) != len(toks):
                    continue
                lbl = m.get("label", "untried")
                if lbl in ("safe", "dead_end") and lookahead_interrupted(m.get("lookahead")):
                    lbl = "uncertain"
                rew = reward_cfg.reward_for(lbl)
                if lbl not in ("fail", "unverifiable") and release_visual_weight:
                    rew += release_visual_weight * advantages.get(tuple(int(t) for t in toks), 0.0)
                if lbl == "safe" and not is_eos:
                    safe_texts.append(action)
                checked_moves.append(
                    CheckedMove(
                        token_ids=tuple(int(t) for t in toks),
                        ref_token_logps=tuple(float(x) for x in logps),
                        label=lbl,
                        reward=rew,
                        text=action,
                        is_eos=is_eos,
                    )
                )

            if not checked_moves:
                continue
            trie = build_teacher_trie(checked_moves, beta=reward_cfg.beta)
            if require_signal and not trie.has_signal():
                continue
            hint_ids = None
            if with_hints and safe_texts:
                hint_ids = tuple(build_prompt_ids(tokenizer, caption, frame, prefix, safe_actions=safe_texts))
            samples.append(
                StepSample(
                    family=row.get("family", ""),
                    caption=caption,
                    frame=frame,
                    prefix=prefix,
                    prompt_ids=tuple(int(t) for t in prompt_ids),
                    moves=trie.moves,
                    trie=trie,
                    hint_prompt_ids=hint_ids,
                )
            )
    return samples


def load_gt_steps(jsonl_path: Path | str, tokenizer) -> list[GTStep]:
    """Load verified ground-truth build steps (excluding EOS) for the NLL anchor."""
    steps_out: list[GTStep] = []
    with Path(jsonl_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("is_eos"):
                continue
            frame = row.get("frame", "identity")
            prefix = row.get("prefix", "")
            target = row["target"]
            if not stable_boundary(tokenizer, prefix, target):
                continue
            prompt_ids = build_prompt_ids(tokenizer, row["caption"], frame, prefix)
            target_ids = encode_action_ids(tokenizer, target, is_eos=False)
            if prompt_ids and target_ids:
                steps_out.append(GTStep(row["family"], tuple(prompt_ids), tuple(target_ids)))
    return steps_out


def _compute_state_loss(
    model,
    sample: StepSample,
    cfg: TrainConfig,
    *,
    r1_base_model=None,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Compute scalar loss for one state (average across moves or safe moves for winner_sft)."""
    if cfg.arm == "winner_sft":
        safe_moves = [m for m in sample.moves if m.label == "safe" and not m.is_eos]
        if not safe_moves:
            return None, {}
        total_nll = None
        total_toks = 0
        for m in safe_moves:
            logits = sequence_logits(model, sample.prompt_ids, m.token_ids).float()
            tgt = torch.tensor(m.token_ids, dtype=torch.long, device=logits.device)
            nll = F.cross_entropy(logits, tgt, reduction="sum")
            total_nll = nll if total_nll is None else (total_nll + nll)
            total_toks += len(m.token_ids)
        loss = total_nll / max(1, total_toks)
        return loss, {"nll_safe": float(loss.detach())}

    # OPSD per-token reverse KL
    total_kl = None
    n_moves = len(sample.moves)
    for m in sample.moves:
        with torch.no_grad():
            with model.disable_adapter():
                if cfg.arm == "opsd_in_context" and sample.hint_prompt_ids is not None:
                    ref_logits = sequence_logits(model, sample.hint_prompt_ids, m.token_ids)
                else:
                    ref_logits = sequence_logits(model, sample.prompt_ids, m.token_ids)

        student_logits = sequence_logits(model, sample.prompt_ids, m.token_ids)
        if cfg.arm == "opsd_in_context" and sample.hint_prompt_ids is not None:
            s_logp = F.log_softmax(student_logits.float(), dim=-1)
            t_logp = F.log_softmax(ref_logits.float(), dim=-1)
            tok_kl = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).clamp_min(0.0)
        else:
            tok_kl = per_token_reverse_kl(student_logits, ref_logits, m.token_ids, sample.trie)

        move_loss = tok_kl.sum() / n_moves
        if r1_base_model is not None and cfg.lambda_r1_kl > 0:
            with torch.no_grad():
                r1_logits = sequence_logits(r1_base_model, sample.prompt_ids, m.token_ids)
            s_logp = F.log_softmax(student_logits.float(), dim=-1)
            r1_logp = F.log_softmax(r1_logits.float(), dim=-1)
            r1_kl = (s_logp.exp() * (s_logp - r1_logp)).sum(dim=-1).clamp_min(0.0).sum() / n_moves
            move_loss = move_loss + cfg.lambda_r1_kl * r1_kl

        total_kl = move_loss if total_kl is None else (total_kl + move_loss)

    return total_kl, {"rev_kl": float(total_kl.detach()) if total_kl is not None else 0.0}


@torch.inference_mode()
def evaluate_validation_samples(
    model,
    val_samples: Sequence[StepSample],
    cfg: TrainConfig,
    *,
    max_samples: int = 128,
) -> dict[str, float]:
    """Compute validation reverse KL, safe-vs-fail logp margin, and early-EOS logp."""
    model.eval()
    subset = list(val_samples[:max_samples])
    if not subset:
        return {"val_states": 0}
    kl_vals: list[float] = []
    safe_logps: list[float] = []
    fail_logps: list[float] = []
    early_eos_logps: list[float] = []
    for sample in subset:
        for m in sample.moves:
            with model.disable_adapter():
                ref_logits = sequence_logits(model, sample.prompt_ids, m.token_ids)
            stud_logits = sequence_logits(model, sample.prompt_ids, m.token_ids)
            kl = per_token_reverse_kl(stud_logits, ref_logits, m.token_ids, sample.trie).sum()
            kl_vals.append(float(kl))

            stud_logp = F.log_softmax(stud_logits.float(), dim=-1)
            tgt = torch.tensor(m.token_ids, dtype=torch.long, device=stud_logp.device)
            seq_logp = float(stud_logp[torch.arange(len(m.token_ids), device=stud_logp.device), tgt].mean())
            if m.label == "safe":
                safe_logps.append(seq_logp)
            elif m.label == "fail":
                fail_logps.append(seq_logp)
            if m.is_eos and m.label == "fail":
                early_eos_logps.append(seq_logp)

    return {
        "val_states": len(subset),
        "val_mean_move_rev_kl": sum(kl_vals) / max(1, len(kl_vals)),
        "val_safe_mean_tok_logp": sum(safe_logps) / len(safe_logps) if safe_logps else float("nan"),
        "val_fail_mean_tok_logp": sum(fail_logps) / len(fail_logps) if fail_logps else float("nan"),
        "val_early_eos_logp": sum(early_eos_logps) / len(early_eos_logps) if early_eos_logps else float("nan"),
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_opsd_round(
    train_steps_jsonl: Path | str,
    val_steps_jsonl: Path | str | None,
    gt_jsonl: Path | str | None,
    cfg: TrainConfig,
    reward_cfg: RewardConfig,
    out_dir: Path,
    *,
    base_checkpoint: Path | str | None = None,
    round_idx: int = 1,
    round1_base_checkpoint: Path | str | None = None,
    resume: bool = False,
    release_visual_weight: float | None = None,
) -> dict[str, Any]:
    """Train one OPSD (or baseline) LoRA round, merge into base, and verify A4 parity."""
    out_dir = Path(out_dir)
    fit_path = out_dir / "fit.json"
    if fit_path.is_file() and resume:
        return json.loads(fit_path.read_text())
    if out_dir.exists() and not resume:
        raise FileExistsError(f"Output directory exists (use --resume): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.arm == "opsd_no_dead_end":
        reward_cfg = RewardConfig(**{**reward_cfg.to_dict(), "ablate_dead_end_as_safe": True})

    model, tokenizer = load_base_model(
        cfg.model_size,
        merged_checkpoint=base_checkpoint,
        load_in_4bit=cfg.load_in_4bit,
    )
    train_samples = load_step_samples(
        train_steps_jsonl,
        tokenizer,
        reward_cfg,
        require_signal=(cfg.arm != "winner_sft" and release_visual_weight is None),
        with_hints=(cfg.arm == "opsd_in_context"),
        release_visual_weight=release_visual_weight or 0.0,
    )
    if cfg.arm == "winner_sft":
        train_samples = [s for s in train_samples if any(m.label == "safe" and not m.is_eos for m in s.moves)]
    if not train_samples:
        raise RuntimeError(f"No usable training samples in {train_steps_jsonl} for arm={cfg.arm}")

    val_samples = (
        load_step_samples(val_steps_jsonl, tokenizer, reward_cfg, require_signal=release_visual_weight is None,
                          release_visual_weight=release_visual_weight or 0.0)
        if val_steps_jsonl is not None and Path(val_steps_jsonl).is_file()
        else []
    )
    gt_steps = (
        load_gt_steps(gt_jsonl, tokenizer)
        if gt_jsonl is not None and Path(gt_jsonl).is_file() and cfg.lambda_gt > 0
        else []
    )

    torch.manual_seed(cfg.seed + round_idx * 1000)
    model = attach_opsd_lora(model, cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    r1_model = None
    if cfg.lambda_r1_kl > 0 and round_idx > 1 and round1_base_checkpoint is not None:
        r1_model, _ = load_base_model(cfg.model_size, merged_checkpoint=round1_base_checkpoint, load_in_4bit=cfg.load_in_4bit)

    state_sampler = FamilyBalancedSampler([(s.family or f"anon_{i}", s) for i, s in enumerate(train_samples)])
    gt_sampler = FamilyBalancedSampler([(g.family, g) for g in gt_steps]) if gt_steps else None

    started = monotonic()
    initial_val = evaluate_validation_samples(model, val_samples, cfg)
    log: list[dict[str, Any]] = []
    grad_norms: list[float] = []

    for update in range(1, cfg.updates_per_round + 1):
        model.train()
        lr = _lr_for_step(update, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        rng = random.Random(cfg.seed + round_idx * 100_000 + update)
        batch = state_sampler.draw(cfg.batch_states, rng)
        main_losses = []
        for sample in batch:
            loss_s, _ = _compute_state_loss(model, sample, cfg, r1_base_model=r1_model)
            if loss_s is not None:
                scaled = loss_s / len(batch)
                scaled.backward()
                main_losses.append(float(loss_s.detach()))

        gt_loss_val = 0.0
        if gt_sampler is not None and cfg.lambda_gt > 0:
            gt_batch = gt_sampler.draw(cfg.gt_batch_size, rng)
            for g in gt_batch:
                logits = sequence_logits(model, g.prompt_ids, g.target_ids).float()
                tgt = torch.tensor(g.target_ids, dtype=torch.long, device=logits.device)
                nll = F.cross_entropy(logits, tgt, reduction="mean")
                weighted = (cfg.lambda_gt / len(gt_batch)) * nll
                weighted.backward()
                gt_loss_val += float(nll.detach()) / len(gt_batch)

        norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip))
        if not math.isfinite(norm) or any(not math.isfinite(x) for x in main_losses):
            raise RuntimeError(f"Non-finite gradient or loss at update {update}: norm={norm}, main={main_losses}")
        grad_norms.append(norm)
        optimizer.step()

        if update % cfg.updates_per_round == 0 or update % cfg.val_interval == 0:
            val_metrics = evaluate_validation_samples(model, val_samples, cfg)
            entry = {
                "update": update,
                "lr": lr,
                "main_loss": sum(main_losses) / max(1, len(main_losses)),
                "gt_nll": gt_loss_val,
                "grad_norm": norm,
                "seconds": monotonic() - started,
                **val_metrics,
            }
            log.append(entry)
            print(f"[round {round_idx} {cfg.arm}] step={update}/{cfg.updates_per_round} loss={entry['main_loss']:.4f} gt={gt_loss_val:.4f} norm={norm:.3f}", flush=True)

    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Merge & verify A4 parity on fixed frame prompts (unless 4-bit quantized base)
    parity: dict[str, Any] = {"skipped_4bit": cfg.load_in_4bit}
    if not cfg.load_in_4bit:
        merged = model.merge_and_unload().eval()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        del model, merged
        torch.cuda.empty_cache()

        check_base, _ = load_base_model(cfg.model_size, merged_checkpoint=base_checkpoint)
        parity_prompts = [
            f"A small red car [frame: {f}]\n"
            for f in ("identity", "x90", "x180", "x270")
        ]
        parity = verify_merge_parity(check_base, adapter_dir, tokenizer, parity_prompts, merged_dir=merged_dir)
        del check_base
        if not parity["passed"] and parity["dtype"] == "torch.bfloat16":
            native_merge = parity
            check_base, _ = load_base_model(cfg.model_size, merged_checkpoint=base_checkpoint, as_float32=True)
            parity = verify_merge_parity(
                check_base, adapter_dir, tokenizer, parity_prompts, merged_dir=merged_dir, save_merged=True,
            )
            parity["initial_bfloat16_merge"] = native_merge
            del check_base
        torch.cuda.empty_cache()
        if not parity["passed"]:
            raise RuntimeError(f"Audit A4 merge parity failed at {out_dir}: {parity}")
    else:
        del model
        torch.cuda.empty_cache()

    if r1_model is not None:
        del r1_model
        torch.cuda.empty_cache()

    fit_summary = {
        "round": round_idx,
        "arm": cfg.arm,
        "train_config": cfg.to_dict(),
        "reward_config": reward_cfg.to_dict(),
        "train_states": len(train_samples),
        "val_states": len(val_samples),
        "gt_steps": len(gt_steps),
        "initial_val": initial_val,
        "log": log,
        "final": log[-1] if log else {},
        "grad_norms": grad_norms,
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir.is_dir() else None,
        "adapter_sha256": _file_sha256(adapter_dir / "adapter_model.safetensors"),
        "parity_a4": parity,
        "seconds": monotonic() - started,
    }
    if release_visual_weight is not None:
        fit_summary["release_visual_weight"] = release_visual_weight
    fit_path.write_text(json.dumps(fit_summary, indent=2) + "\n")
    return fit_summary

"""Audit A4: Verify logits-equality parity for merged LoRA adapters and Week 3 manifest."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
from pathlib import Path

import torch

from e2brick_plus.opsd.config import TrainConfig
from e2brick_plus.opsd.models import attach_opsd_lora, load_base_model, verify_merge_parity
from e2brick_plus.opsd.prompts import format_caption

OUT_DEFAULT = Path("outputs/thesis_physics/physbrick_opsd_20261209/audit_a4")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    prompts = [
        f"{format_caption('A small red brick car with four black wheels.', frame)}\n"
        for frame in ("identity", "x90", "x180", "x270")
    ] + [
        f"{format_caption('A tall white lamp post.', frame)}\na brick 2x2 round | white\n"
        for frame in ("identity", "x90", "x180", "x270")
    ]

    results = {}
    # 1. Fresh 1-step-updated OPSD LoRA adapter save -> reload -> merge_and_unload parity
    model, tok = load_base_model("0.6b")
    cfg = TrainConfig()
    peft_model = attach_opsd_lora(model, cfg)
    # Run one tiny gradient step so LoRA B weights are non-zero!
    peft_model.train()
    ids = torch.tensor([tok.encode(prompts[0], add_special_tokens=False) + [100, 101]], device=peft_model.device)
    loss = peft_model(ids, labels=ids).loss
    loss.backward()
    for p_param in peft_model.parameters():
        if p_param.requires_grad and p_param.grad is not None:
            p_param.data.add_(p_param.grad, alpha=-1e-3)
    peft_model.eval()

    with tempfile.TemporaryDirectory() as tmp:
        ad_dir = Path(tmp) / "adapter"
        mg_dir = Path(tmp) / "merged"
        peft_model.save_pretrained(ad_dir)
        merged = peft_model.merge_and_unload().eval()
        merged.save_pretrained(mg_dir)
        tok.save_pretrained(mg_dir)
        del peft_model, merged, model
        gc.collect()
        torch.cuda.empty_cache()

        fresh_base, _ = load_base_model("0.6b")
        results["opsd_1step_lora"] = verify_merge_parity(fresh_base, ad_dir, tok, prompts, merged_dir=mg_dir)
        del fresh_base
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Frozen Week 3 adapters parity + manifest SHA-256 check
    import ast

    tree = ast.parse(Path("experiments/physbrick_week3/week3_common.py").read_text())
    manifest = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MANIFEST" for t in node.targets)
    )

    for name, rel in (
        ("dpop_mixed_mid", "outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter"),
        ("winner_sft_noeos", "outputs/thesis_physics/physbrick_dpop_run_20261208/stage22b_train/winner_sft_noeos/step_150/adapter"),
    ):
        ad_path = Path(rel)
        sha = hashlib.sha256((ad_path / "adapter_model.safetensors").read_bytes()).hexdigest()
        assert sha == manifest[str(ad_path / "adapter_model.safetensors")]
        base, _ = load_base_model("0.6b")
        res = verify_merge_parity(base, ad_path, tok, prompts)
        res["adapter_sha256"] = sha
        results[name] = res
        del base
        gc.collect()
        torch.cuda.empty_cache()

    # 3. FP32 exact algebraic parity check on dpop_mixed_mid
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from e2brick_plus.opsd.models import _resolve_repo_path

    m32 = AutoModelForCausalLM.from_pretrained(
        _resolve_repo_path("Qwen/Qwen3-0.6B"), local_files_only=True, dtype=torch.float32, device_map={"": 0}
    )
    for repo in ("kulits/BrickNet-0.6B-PT", "kulits/BrickNet-0.6B-SFT"):
        m32 = PeftModel.from_pretrained(m32, _resolve_repo_path(repo), local_files_only=True).merge_and_unload()
        m32.__dict__.pop("peft_config", None)
    dpop_path = Path("outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter")
    peft32 = PeftModel.from_pretrained(m32, dpop_path, local_files_only=True).eval()
    with torch.inference_mode():
        u32 = [peft32(torch.tensor([tok.encode(pr, add_special_tokens=False)], device=peft32.device), use_cache=False).logits[0, -1, :].cpu() for pr in prompts]
        m32_merged = peft32.merge_and_unload().eval()
        m32_merged.__dict__.pop("peft_config", None)
        m32_out = [m32_merged(torch.tensor([tok.encode(pr, add_special_tokens=False)], device=m32_merged.device), use_cache=False).logits[0, -1, :].cpu() for pr in prompts]
    fp32_diffs = [torch.abs(a - b) for a, b in zip(u32, m32_out)]
    fp32_max = max(float(d.max()) for d in fp32_diffs)
    fp32_mean = sum(float(d.mean()) for d in fp32_diffs) / len(fp32_diffs)
    results["dpop_mixed_mid_fp32"] = {
        "num_prompts": len(prompts),
        "max_abs_diff": fp32_max,
        "mean_abs_diff": fp32_mean,
        "top1_matches": sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(u32, m32_out)),
        "passed": fp32_max <= 1e-3,
    }
    del peft32, m32_merged
    gc.collect()
    torch.cuda.empty_cache()

    go = all(v["passed"] for v in results.values())
    summary = {"go": go, "checks": results}
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Audit A4 · Adapter Merge Parity"]
    for name, res in results.items():
        lines.append(
            f"- **{name}:** max_abs_diff={res['max_abs_diff']:.6f}, mean_abs_diff={res['mean_abs_diff']:.6f}, "
            f"max_kl={res.get('max_kl')}, top1_matches={res['top1_matches']}/{res['num_prompts']}, "
            f"reloaded_diff={res.get('reloaded_max_abs_diff')}, passed={res['passed']}"
        )
    lines.append(f"**Overall A4 Verdict:** **{'GO' if go else 'NO-GO'}**")
    (args.out / "REPORT.md").write_text("\n\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

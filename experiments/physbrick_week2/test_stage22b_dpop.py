"""Preflight gates for DPOP and BF16 adapter merging."""

from statistics import median
from time import perf_counter

from peft import PeftModel
import torch
import torch.nn.functional as F

from experiments.thesis_physics.caption_generation import proposals
from stage22_train import SEED, example, make_batch, make_lora, target_logps
from stage22b_common import anchor_sampler, dpop_loss, load_merged_model, sample_anchors
from week2 import FIT, load_model, require_reference

ROOT = "a plate 2x4 | red\n"
CHILD = "b brick 2x4 | blue\na stud open a tube a 0\n"
ALT_CHILD = "b brick 2x4 | yellow\na stud open a tube a 90\n"
CAPTION = "A red base supports a blue brick."


def test_dpop_hinge_math():
    neg = torch.tensor([-3.])
    ref_pos, ref_neg = torch.tensor([-2.]), torch.tensor([-3.])
    sizes = torch.tensor([4])
    above = torch.tensor([-1.5])
    expected = -F.logsigmoid(.2 * (above - ref_pos)).mean() + .1 * (-above / sizes).mean()
    torch.testing.assert_close(dpop_loss(above, neg, ref_pos, ref_neg, sizes), expected, atol=0, rtol=0)
    below = torch.tensor([-2.5], requires_grad=True)
    preserved = dpop_loss(below, neg, ref_pos, ref_neg, sizes)
    standard = dpop_loss(below, neg, ref_pos, ref_neg, sizes, lambda_dpop=0.)
    assert preserved > standard
    grad_preserved, = torch.autograd.grad(preserved, below)
    grad_standard, = torch.autograd.grad(standard, below)
    assert -grad_preserved > -grad_standard > 0


def test_no_eos_anchor_batch():
    source = anchor_sampler([
        ("a", "gt_step", "build a"), ("a", "gt_eos", "stop a"),
        ("b", "gt_step", "build b"), ("b", "gt_eos", "stop b"), ("c", "gt_eos", "stop c"),
    ])
    for update in range(1, 151):
        rows = sample_anchors(source, update)
        assert len(rows) == 4 and all(row in {"build a", "build b"} for row in rows)
        assert rows == sample_anchors(source, update)


@torch.inference_mode()
def per_token_logps(model, examples, pad):
    output = []
    for row in examples:
        ids, labels, attention, positions = make_batch([row], pad, model.device)
        width = len(row.target)
        logits = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                       use_cache=False, logits_to_keep=width + 1).logits[0, :-1]
        output.append(-F.cross_entropy(logits.float(), labels[0, -width:], reduction="none"))
    return output


def test_merged_lora_parity_and_speed():
    reference = require_reference()
    adapter = FIT / "physics_dpo_eq_only/adapter"
    raw, tok = load_model(reference)
    exact = PeftModel.from_pretrained(raw.float(), adapter, local_files_only=True).eval()
    fixtures = ((CAPTION, "", ROOT), (CAPTION, ROOT, CHILD), (CAPTION, ROOT, ALT_CHILD),
                ("A yellow rectangular plate.", "", "a plate 2x4 | yellow\n"))
    rows = [example(tok, dict(caption=caption, prefix=prefix), action)
            for caption, prefix, action in fixtures]
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        expected = per_token_logps(exact, rows, tok.eos_token_id)
        exact = exact.merge_and_unload().eval()
        actual = per_token_logps(exact, rows, tok.eos_token_id)
    finally:
        torch.set_float32_matmul_precision(precision)
    exact_exp = torch.cat(expected)
    exact_out = torch.cat(actual)
    exact_seq_exp = torch.stack([x.sum() for x in expected])
    exact_seq_out = torch.stack([x.sum() for x in actual])
    print(f"FP32 max sequence abs delta={(exact_seq_out - exact_seq_exp).abs().max().item():.8f}; "
          f"max token abs delta={(exact_out - exact_exp).abs().max().item():.8f}", flush=True)
    torch.testing.assert_close(exact_seq_out, exact_seq_exp, atol=1e-4, rtol=0)
    torch.testing.assert_close(exact_out, exact_exp, atol=1e-4, rtol=0)
    del exact, raw
    torch.cuda.empty_cache()

    unmerged, _ = load_model(reference, adapter)
    merged, _ = load_merged_model(reference, adapter)
    before = per_token_logps(unmerged, rows, tok.eos_token_id)
    after = per_token_logps(merged, rows, tok.eos_token_id)

    def generation_time(model):
        torch.cuda.synchronize()
        start = perf_counter()
        proposals(model, tok, CAPTION, ROOT, 12, width=4)
        torch.cuda.synchronize()
        return perf_counter() - start

    for model in (unmerged, merged):
        for _ in range(3):
            generation_time(model)
    times = {"unmerged": [], "merged": []}
    order = [("unmerged", unmerged), ("merged", merged)]
    for trial in range(8):
        for name, model in order[::1 if trial % 2 == 0 else -1]:
            times[name].append(generation_time(model))
    unmerged_delta = (torch.cat(before) - exact_exp).abs().max().item()
    merged_delta = (torch.cat(after) - exact_exp).abs().max().item()
    medians = {key: median(values) for key, values in times.items()}
    print(f"BF16 max token abs delta vs FP32: merged={merged_delta:.6f}, unmerged={unmerged_delta:.6f}; "
          f"width-4 proposal seconds={medians}", flush=True)
    assert torch.isfinite(torch.cat(after)).all()
    torch.testing.assert_close(torch.cat(after), exact_exp, atol=.5, rtol=0)
    assert medians["merged"] <= medians["unmerged"], medians


def test_one_step_lora_optimization():
    raw, tok = load_model(require_reference())
    rows = [example(tok, dict(caption=CAPTION, prefix=ROOT), action) for action in (CHILD, ALT_CHILD)]
    with torch.no_grad():
        reference, _ = target_logps(raw, rows, tok.eos_token_id)
    torch.manual_seed(SEED)
    model = make_lora(raw).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01)

    def measure():
        scores, sizes = target_logps(model, rows, tok.eos_token_id)
        loss = dpop_loss(scores[:1], scores[1:], reference[:1], reference[1:], sizes[:1])
        return loss, scores

    initial_loss, initial = measure()
    initial_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.)
    assert torch.isfinite(grad_norm) and grad_norm > 0
    optimizer.step()
    with torch.no_grad():
        updated_loss, updated = measure()
    assert updated_loss < initial_loss
    assert updated[0] - updated[1] > initial[0] - initial[1]
    assert updated[0] >= reference[0]

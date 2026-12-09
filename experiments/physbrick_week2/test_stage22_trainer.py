"""Test Week 2 token, mask, reference and optimization parity before training."""

import pytest
import torch

from experiments.thesis_physics.caption_generation import proposals
from stage22_train import dpo_loss, example, make_batch, make_lora, target_logps
from week2 import load_model, require_reference

ROOT = "a plate 2x4 | red\n"
CHILD = "b brick 2x4 | blue\na stud open a tube a 0\n"
CAPTION = "A red base supports a blue brick."


class CapturePrompt:
    device = torch.device("cpu")

    def generate(self, ids, **kwargs):
        self.ids = ids[0].tolist()
        pad = kwargs["pad_token_id"]
        return torch.cat((ids, torch.full((len(ids), 1), pad)), dim=1)


@pytest.fixture(scope="module")
def frozen():
    return load_model(require_reference())


def test_token_parity(frozen):
    _, tok = frozen
    capture = CapturePrompt()
    for prefix, action in (("", ROOT), (ROOT, CHILD)):
        proposals(capture, tok, CAPTION, prefix, 0, width=1)
        sample = example(tok, dict(caption=CAPTION, prefix=prefix), action)
        assert list(sample.prompt) == capture.ids
        assert list(sample.target) == tok.encode(action, add_special_tokens=False)


def test_reference_adapter_parity(frozen):
    raw, tok = frozen
    items = [example(tok, dict(caption=CAPTION, prefix=ROOT), CHILD)]
    with torch.inference_mode():
        reference, _ = target_logps(raw, items, tok.eos_token_id)
    wrapped = make_lora(raw).eval()
    with torch.inference_mode(), wrapped.disable_adapter():
        disabled, _ = target_logps(wrapped, items, tok.eos_token_id)
    torch.testing.assert_close(reference, disabled, atol=1e-4, rtol=0)
    wrapped.unload()


def test_padding_mask_invariance(frozen):
    model, tok = frozen
    model.eval()
    captions = [CAPTION, "A tall step.", "A small build with a wide red platform.",
                "The red plate forms the center of the model, and both sides carry upright decorative elements."]
    items = [example(tok, dict(caption=caption, prefix=ROOT if i else ""), CHILD if i else ROOT)
             for i, caption in enumerate(captions)]
    with torch.inference_mode():
        padded, padded_sizes = target_logps(model, items, tok.eos_token_id)
        singles, single_sizes = zip(*(target_logps(model, [item], tok.eos_token_id) for item in items))
    torch.testing.assert_close(padded, torch.cat(singles), atol=1e-4, rtol=0)
    torch.testing.assert_close(padded_sizes, torch.cat(single_sizes), atol=0, rtol=0)


def test_dpo_step_and_eos(frozen):
    _, tok = frozen
    record = dict(caption=CAPTION, prefix=ROOT)
    row = example(tok, record, "", eos=True)
    _, labels, _, _ = make_batch([row, example(tok, record, CHILD)], tok.eos_token_id, "cpu")
    assert labels[0][labels[0] != -100].tolist() == [tok.eos_token_id]
    logits = torch.nn.Parameter(torch.tensor([0., 0., 0.]))
    optimizer = torch.optim.SGD([logits], lr=.1)

    def measure():
        pos, neg, anchor = logits.log_softmax(0)
        base = torch.full((1,), -torch.log(torch.tensor(3.)))
        main = dpo_loss(pos[None], neg[None], base, base, torch.ones(1))
        return main - .25 * anchor, pos - neg

    initial_loss, initial_margin = measure()
    initial_loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([logits], 1.)
    assert torch.isfinite(norm)
    optimizer.step()
    loss, margin = measure()
    assert loss < initial_loss and margin > initial_margin

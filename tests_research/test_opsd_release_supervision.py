"""Compatibility and analytic checks for release-conditioned OPSD supervision."""

import copy
import json
import math

import numpy as np
import pytest
import torch

from e2brick_plus.opsd.config import RewardConfig
from e2brick_plus.opsd.physics import load_opsd_profile, replay_opsd
from e2brick_plus.opsd.prompts import frame_rotation
from e2brick_plus.opsd.release_supervision import RELEASE_SCHEMA_V1, paired_advantages, release_prompt_ids
from e2brick_plus.opsd.teacher import per_token_reverse_kl
from e2brick_plus.opsd.trainer import load_step_samples
from experiments.physbrick_opsd.diagnostic.support_release import TablePlan, certify_table_plan


class TextTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def row_fixture():
    first, second = [1, 2], [1, 3]
    row = {"family": "fixture", "caption": "An asymmetric red and white car", "frame": "x180", "prefix": "",
           "tried_moves": [], "release_supervision": {
               "schema": RELEASE_SCHEMA_V1, "release_frame": "identity", "continuation_seeds": [31, 73],
               "preferences": [{"seed": seed, "first_token_ids": first, "second_token_ids": second, "vote": 1}
                               for seed in (31, 73)],
           }}
    for tokens, digest in ((first, "left"), (second, "right")):
        row["tried_moves"].append({
            "action": str(tokens), "token_ids": tokens, "ref_token_logps": [math.log(.5), math.log(.2)],
            "label": "safe", "immediate_admissible": True, "endpoints": [
                {"seed": seed, "status": "released", "stop_reason": "eos", "released_cad_sha256": digest}
                for seed in (31, 73)],
        })
    return row


def load_fixture(path, row, weight, tokenizer):
    path.write_text(json.dumps(row) + "\n")
    return load_step_samples(path, tokenizer, RewardConfig(), release_visual_weight=weight,
                             require_signal=False)[0]


def test_versioned_row_uses_exact_prompt_and_zero_weight_matches_old_loss(tmp_path):
    row = row_fixture()
    tokenizer = TextTokenizer()
    row["prompt_ids"] = release_prompt_ids(tokenizer, row["caption"], row["frame"], "identity", "")
    legacy = dict(row)
    del legacy["release_supervision"]
    path = tmp_path / "steps.jsonl"
    old = load_fixture(path, legacy, 0, tokenizer)
    new = load_fixture(path, row, 0, tokenizer)
    assert new.prompt_ids == old.prompt_ids
    assert new.trie.teacher_action_probs() == old.trie.teacher_action_probs()
    logits = torch.tensor([[0., 1., -1., -1.], [1., 0., 0., 0.]])
    for move in new.moves:
        assert torch.equal(per_token_reverse_kl(logits, logits, move.token_ids, old.trie),
                           per_token_reverse_kl(logits, logits, move.token_ids, new.trie))
    row["release_supervision"]["release_frame"] = "x90"
    with pytest.raises(ValueError, match="prompt"):
        load_fixture(path, row, 0, tokenizer)


def test_release_reward_survives_serialization_and_swaps_lift(tmp_path):
    row = row_fixture()
    path = tmp_path / "steps.jsonl"
    plus = load_fixture(path, row, .25, TextTokenizer()).trie.teacher_action_probs()
    normalizer = .8 + .1 * math.exp(1.25) + .1 * math.exp(.75)
    assert plus[(1, 2)] == pytest.approx(.1 * math.exp(1.25) / normalizer)
    assert plus[(1, 3)] == pytest.approx(.1 * math.exp(.75) / normalizer)
    for vote in row["release_supervision"]["preferences"]:
        vote["vote"] = -1
    minus = load_fixture(path, row, .25, TextTokenizer()).trie.teacher_action_probs()
    assert minus[(1, 3)] == pytest.approx(plus[(1, 2)])
    assert minus[(1, 2)] == pytest.approx(plus[(1, 3)])


@pytest.mark.parametrize("change", ["unknown", "budget", "missing", "same_cad", "opposite_vote"])
def test_unqualified_pairs_produce_no_semantic_update(change, tmp_path):
    row = row_fixture()
    endpoint = row["tried_moves"][1]["endpoints"][1]
    if change == "unknown":
        endpoint["status"] = "unknown"
    elif change == "budget":
        endpoint["stop_reason"] = "token_cap"
    elif change == "missing":
        endpoint.pop("released_cad_sha256")
    elif change == "same_cad":
        endpoint["released_cad_sha256"] = "left"
    else:
        row["release_supervision"]["preferences"][1]["vote"] = -1
    path = tmp_path / "steps.jsonl"
    weighted = load_fixture(path, row, .25, TextTokenizer())
    assert [move.reward for move in weighted.moves] == [1., 1.]


def test_duplicates_need_an_aggregated_receipt_before_the_teacher():
    row = row_fixture()
    moves = row["tried_moves"]
    moves.append(copy.deepcopy(moves[0]))
    with pytest.raises(ValueError, match="Duplicate native moves"):
        paired_advantages(moves, [31, 73], [])


def test_asymmetric_cad_replays_and_releases_in_both_directions():
    program = "a plate 1x1 | white\nb brick 1x1 | red\na stud stud a hole a 0\n"
    profile = load_opsd_profile()
    design, _ = replay_opsd(program, "identity", profile=profile)
    assert design is not None
    for assembly, release in (("identity", "x180"), ("x180", "identity")):
        graph, receipt = certify_table_plan(TablePlan(program, assembly, release, (0, 1)), design.graph, profile)
        assert graph is not None and receipt["status"] == "released"
        assert all(item["accepted"] for item in receipt["prefixes"])
        transform = np.asarray(receipt["assembly_to_release"])
        np.testing.assert_allclose(transform[:3, :3], frame_rotation(release) @ frame_rotation(assembly).T)
        assert graph.colors == design.graph.colors
        assert np.sign(graph.transforms[1, 1, 3] - graph.transforms[0, 1, 3]) == (1 if release == "x180" else -1)

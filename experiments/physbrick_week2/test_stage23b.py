"""Regression checks for hybrid width, the fixed-prefix metrics, and the mid sampler."""

from xml.etree import ElementTree

import pytest
import torch
import torch.nn.functional as F

from controller import generate
from generate import policy_for
from joint_coverage import JointMenus
from stage22b_common import EVAL as DPOP_EVAL, dpop_loss, load_merged_model
from stage23b_probe import counts
from stage23b_screen import OUT
from stage23b_train_mid import depth_counts, sample_stream
from week2 import LIMITS, PROFILES, TABLE, read, recount, require_reference


@pytest.fixture(scope="module")
def generate_fixed():
    model, tokenizer = load_merged_model(require_reference())
    table = read(TABLE)
    pairs = JointMenus(read(PROFILES)).get
    archived = read(DPOP_EVAL / "physbrick_w4/memory_pilot/base_ref/0/P01.json")

    def run(width, root_width):
        draft, menu, pending = policy_for(model, tokenizer, "catalogue", table, {}, archived["seed"],
                                          pair_menu=pairs, native_first=True)
        _, result = generate(archived["caption"], draft, policy=menu, seed=archived["seed"], root_select=True,
                             pending_requirement=pending, queue_limit=width, root_queue_limit=root_width,
                             record_draws=True, full_slates=True, **LIMITS)
        recount(result)
        return result, archived

    return run


def test_default_root_width_archived_parity(generate_fixed):
    result, archived = generate_fixed(4, None)
    for key in ("program", "stop", "depth", "rotation", "placements", "checks", "draws", "geometry_calls",
                "model_calls", "mask_forwards"):
        assert result[key] == archived[key], key


def test_hybrid_width(generate_fixed):
    result, _ = generate_fixed(2, 4)
    batches = [row for row in result["menus"] if row["mode"] == "proposal_batch"]
    assert len(batches) > 1 and batches[0]["width"] == len(batches[0]["draws"]) == 4
    assert all(0 < len(row["draws"]) <= row["width"] <= 2 for row in batches[1:])


def test_depth_strata_and_streams():
    assert depth_counts() == {0: 398, 1: 530, 2: 844}

    class Pool:
        def __init__(self, token):
            self.token = token

        def draw(self, number, rng):
            return [self.token] * number

    pools = [Pool(i) for i in range(4)]
    for arm, sizes in (("dpop_eq_mid", (3, 3, 6, 0)), ("dpop_mixed_mid", (2, 2, 2, 6)),
                       ("dpop_collision_mid", (0, 0, 0, 12))):
        assert sample_stream(pools, arm, 19) == [[i] * n for i, n in enumerate(sizes)]


def test_mid_hinge():
    pos, neg = torch.tensor([-1., -3.]), torch.tensor([-4., -4.])
    ref_pos, ref_neg = torch.tensor([-2., -2.]), torch.tensor([-3., -3.])
    sizes = torch.tensor([4, 3])
    margin = (pos - ref_pos) - (neg - ref_neg)
    expected = -F.logsigmoid(.2 * (margin - torch.tensor([0., 1.5]))) + .1 * (-pos / sizes)
    torch.testing.assert_close(dpop_loss(pos, neg, ref_pos, ref_neg, sizes, lambda_dpop=1.5), expected.mean())


def test_probe_denominators():
    rows = [dict(eos=True, complete=False)] * 2 + [dict(eos=False, complete=False)] * 3 + [
        dict(eos=False, complete=True, receipt=dict(geometry="PASS", load=dict(status=verdict)))
        for verdict in ("PASS", "FAIL", "UNKNOWN")]
    root, later = counts(rows, 0), counts(rows, 1)
    assert root == {"eos_rate": [2, 8], "geom_pass": [3, 8], "cond_eq_pass": [1, 3], "joint_pass": [1, 8],
                    "unknown_rate": [1, 3]}
    assert later == dict(root, geom_pass=[3, 6])


def require_stage23b_tests():
    rows = ElementTree.parse(OUT / "preflight.xml").findall(".//testcase")
    assert len(rows) == 5 and not any(row.find(key) is not None for row in rows for key in ("failure", "error", "skipped"))

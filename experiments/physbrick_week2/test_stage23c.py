"""Preflight for the 9:3 allocation, diagnostic routing and hybrid width."""

from types import SimpleNamespace
from xml.etree import ElementTree

from controller import generate
from generate import policy_for
from stage22_train import read_pairs
from stage22b_common import load_merged_model
from stage22b_train import adapter_hashes
from stage23b_screen import MID, route_draft
from stage23b_train_mid import pools_for, sample_stream_counts
from stage23c_fit_9_3 import COUNTS, OUT
from test_stage23b import generate_fixed  # noqa: F401 - shared GPU fixture
from week2 import HARVEST, LIMITS, jsonl, read, recount, require_reference, tokenizer_only


def test_9_3_sampler():
    path = HARVEST / "train_pairs.jsonl"
    pairs = read_pairs(tokenizer_only(), path)
    pools = pools_for(pairs)
    raw = list(jsonl(path))
    assert tuple(len(pool.by_family) for pool in pools) == tuple(
        len(set(pool.families)) for pool in pools)
    for update in (1, 25, 150):
        root, depth_one, equilibrium, geometry = sample_stream_counts(pools, COUNTS, update)
        assert (len(root), len(depth_one), len(equilibrium), len(geometry)) == (2, 0, 1, 9)
        assert all(not raw[i]["prefix"] and pairs[i].kind == "equilibrium" for i in root)
        assert all(pairs[i].kind == "equilibrium" for i in equilibrium)
        assert all(pairs[i].kind == "geometry" for i in geometry)


def test_root_route_and_disabled_parity():
    body = "dpop_collision_mid"
    root = "dpop_eq_mid"
    calls = []
    wrapper = route_draft(lambda *_: [body], lambda *_: [root], calls, body_arm=body, root_arm=root)
    assert [wrapper("", SimpleNamespace(depth=depth), 0, 1) for depth in (0, 1, 2)] == [[root], [body], [body]]
    assert [(call["depth"], call["arm"]) for call in calls] == [(0, root), (1, body), (2, body)]

    reference = require_reference()
    folder = MID / body / "step_150/adapter"
    assert adapter_hashes(folder) == read(MID / "training_decision.json")["arms"][body]["checkpoint"]
    model, tokenizer = load_merged_model(reference, folder)
    archived = read(MID / "stage_1b/native_w1/memory_pilot/dpop_collision_mid/0/S01.json")
    draft, menu, pending = policy_for(model, tokenizer, "native", {}, {}, archived["seed"])
    _, row = generate(archived["caption"], route_draft(draft), policy=menu, seed=archived["seed"],
                      pending_requirement=pending, queue_limit=1, full_slates=True, record_draws=True, **LIMITS)
    recount(row)
    for key in ("program", "depth", "stop", "rotation", "draws", "placements", "checks", "geometry_calls", "menus"):
        assert row[key] == archived[key]


def test_hybrid_width_parity(generate_fixed):
    row, _ = generate_fixed(2, 4)
    batches = [menu for menu in row["menus"] if menu["mode"] == "proposal_batch"]
    assert len(batches) > 1 and batches[0]["width"] == len(batches[0]["draws"]) == 4
    assert all(0 < len(batch["draws"]) <= batch["width"] <= 2 for batch in batches[1:])


def require_tests():
    rows = ElementTree.parse(OUT / "preflight.xml").findall(".//testcase")
    assert len(rows) == 3 and not any(row.find(key) is not None for row in rows for key in ("failure", "error", "skipped"))

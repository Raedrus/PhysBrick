"""Versioned release prompts and paired, certified endpoint supervision."""

from itertools import combinations

from .config import FRAMES
from .prompts import build_prompt_ids


RELEASE_SCHEMA_V1 = "physbrick_release_v1"


def format_release_caption(caption, assembly_frame, release_frame):
    if assembly_frame not in FRAMES or release_frame not in FRAMES:
        raise ValueError("Release prompts need two supported root frames")
    return f"{caption} [frame: {assembly_frame}] [release: {release_frame}]"


def release_prompt_ids(tokenizer, caption, assembly_frame, release_frame, prefix):
    """The two named root frames determine the exact assembly-to-release rotation."""
    return build_prompt_ids(tokenizer, format_release_caption(caption, assembly_frame, release_frame), None, prefix)


def certified_endpoint(record):
    digest = record.get("released_cad_sha256")
    return record.get("stop_reason") in ("eos", "immediate_eos") and record.get("status") == "released" and digest


def paired_advantages(moves, seeds, preferences):
    """Average supported repeat preferences over all scheduled siblings for each admissible move."""
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Release preference requires distinct matched seeds")
    eligible = {}
    for move in moves:
        if not move.get("immediate_admissible"):
            continue
        key = tuple(move["token_ids"])
        if key in eligible:
            raise ValueError("Duplicate native moves must be merged before preference aggregation")
        endpoints = move.get("endpoints", [])
        by_seed = {endpoint["seed"]: endpoint for endpoint in endpoints}
        if len(by_seed) != len(endpoints):
            raise ValueError("Repeated continuation receipt for a native move and seed")
        eligible[key] = by_seed
    votes = {key: 0.0 for key in eligible}
    review_map = {}
    for review in preferences:
        first, second = tuple(review["first_token_ids"]), tuple(review["second_token_ids"])
        if first == second or review["vote"] not in (-1, 0, 1):
            raise ValueError("Invalid release preference")
        if first > second:
            first, second, signed_vote = second, first, -review["vote"]
        else:
            signed_vote = review["vote"]
        key = (first, second, review["seed"])
        if key in review_map:
            raise ValueError("Each branch pair and seed needs one adjudicated vote")
        review_map[key] = signed_vote

    for first, second in combinations(sorted(eligible), 2):
        pair = []
        for seed in seeds:
            left = certified_endpoint(eligible[first].get(seed, {}))
            right = certified_endpoint(eligible[second].get(seed, {}))
            if left and right and left != right:
                pair.append(review_map.get((first, second, seed), 0))
            else:
                pair.append(0)
        if pair[0] != 0 and all(vote == pair[0] for vote in pair):
            votes[first] += pair[0]
            votes[second] -= pair[0]
    return {key: vote / max(1, len(eligible) - 1) for key, vote in votes.items()}

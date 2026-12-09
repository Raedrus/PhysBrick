"""Deterministic extraction and native host gating for explicit support relations."""
import re
from functools import lru_cache

import bricknet
from bricknet.tree import id2i

SUPPORT = re.compile(
    r"(?P<load>[^.,;]+?)\s+(?:is\s+|are\s+)?(?:supported by|held up by|rests? on|resting on)\s+(?P<support>[^.,;]+)",
    re.I,
)
STOP = frozenset("a an and at by in is its of on or the to this with lego model built placed piece it has main small".split())


def words(text):
    return {s.removesuffix("s") for s in re.findall(r"[a-z]+", text.lower())} - STOP


@lru_cache(maxsize=1)
def colors():
    return sorted(bricknet.load_catalog().color_to_code, key=lambda x: (-len(x), x))


def color(phrase):
    return next((shade for shade in colors()
                 if re.search(r"\b" + re.escape(shade) + r"\b", phrase.lower())), "")


def matches(phrase, part, *, require_color=True):
    dimensions = set(re.findall(r"\b\d+x\d+(?:x\d+)?\b", phrase.lower()))
    part_dimensions = set(re.findall(r"\b\d+x\d+(?:x\d+)?\b", part.lower()))
    mould, _, shade = part.partition(" | ")
    requested_color = color(phrase)
    nouns = {w for w in words(phrase) - words(requested_color) if len(w) > 1}
    return (dimensions <= part_dimensions and bool(nouns & words(mould))
            and (not require_color or not requested_color or shade == requested_color))


def support_relation(caption):
    result = SUPPORT.search(caption)
    return result.groupdict() if result else None


def allows_host(relation, load_name, host, placed_names):
    if relation is None or not matches(relation["load"], load_name, require_color=False):
        return True
    if not matches(relation["load"], load_name):
        return False
    allowed = [i for i, name in enumerate(placed_names) if matches(relation["support"], name)]
    return host in allowed


def score_action(relation, action, placed_names):
    lines = action.splitlines()
    if relation is None or len(lines) != 2:
        return None
    load = lines[0].split(" ", 1)[1]
    if not matches(relation["load"], load, require_color=False):
        return None
    return allows_host(relation, load, id2i(lines[1].split()[0]), placed_names)

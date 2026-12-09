"""Reserve bounded proposals for an explicit, unresolved support relation."""
from functools import lru_cache
from itertools import islice
import re

import bricknet
from bricknet.tree import i2id

from controller import Offer, realize
from decoding import interleave
from relations import color, words


DIMENSIONS = re.compile(r"\b\d+x\d+(?:x\d+)?\b")
DETERMINERS = re.compile(r"^(?:the |an? )")
PARTS = frozenset(("panel", "plate", "tile", "brick", "beam", "dish", "bar"))
RESERVED_POSES = 24


def terms(phrase):
    shade = color(phrase)
    phrase = DETERMINERS.sub("", phrase.strip().lower())
    return words(phrase) - words(shade), set(DIMENSIONS.findall(phrase))


def matches(phrase, name):
    requested, dimensions = terms(phrase)
    return bool(requested & PARTS) and requested <= words(name) and dimensions <= set(DIMENSIONS.findall(name))


@lru_cache(maxsize=256)
def moulds(phrase):
    requested, _ = terms(phrase)
    catalog = bricknet.load_catalog()
    ranked = [(len(words(name) - requested), name, part_id)
              for name, part_id in catalog.name_to_id.items() if matches(phrase, name)]
    return tuple((name, part_id) for _, name, part_id in sorted(ranked)[:3])


class RequiredSupport:
    def __init__(self, decoder):
        self.decoder = decoder
        self.catalog = decoder.catalog

    def participants(self, caption, state):
        relation = self.decoder.relation_for(caption)
        if not state.depth or not relation or not color(relation["load"]) or not moulds(relation["load"]):
            return None, [], []
        found = {}
        for role in ("load", "support"):
            phrase = relation[role]
            shade = color(phrase)
            found[role] = [
                index for index, (part_id, code) in enumerate(zip(state.graph.part_ids, state.graph.colors))
                if matches(phrase, self.catalog.id_to_name[part_id])
                and (not shade or self.catalog.code_to_color[code] == shade)
            ]
        return relation, found["load"], found["support"]

    def satisfied(self, loads, hosts, state):
        return any((int(edge["a"]) in hosts and int(edge["b"]) in loads)
                   or (int(edge["b"]) in hosts and int(edge["a"]) in loads)
                   for edge in state.graph.edges)

    def pending(self, caption, state):
        relation, loads, hosts = self.participants(caption, state)
        return bool(relation and hosts and not self.satisfied(loads, hosts, state))

    def offers(self, caption, state, ledger):
        relation, loads, hosts = self.participants(caption, state)
        if not hosts or self.satisfied(loads, hosts, state):
            return
        shade = color(relation["load"])
        def bindings(host, name, part_id):
            host_id = state.graph.part_ids[host]
            commands = self.decoder.candidates(host_id, part_id, True)
            # Horizontal stud-on-hole connections tend to seat the child above its support.
            ranked = sorted(commands, key=lambda line: (
                not line.startswith("stud stud "), not line.endswith(" 0")))
            return (f"{i2id(state.depth)} {name} | {shade}\n{i2id(host)} {line}\n" for line in ranked)

        menus = [bindings(host, name, part_id) for name, part_id in moulds(relation["load"]) for host in hosts]
        record = dict(mode="required_support", relation=relation, hosts=hosts, attempts=[])
        ledger.menus.append(record)
        for action in islice(interleave(menus), RESERVED_POSES):
            if not ledger.available():
                break
            ledger.placements += 1
            ledger.geometry_calls += 1
            prepared, reason = realize(state, action, state.rotation)
            record["attempts"].append(dict(action=action, geometry=reason))
            if prepared is not None:
                yield Offer((action,), "required_support"), prepared

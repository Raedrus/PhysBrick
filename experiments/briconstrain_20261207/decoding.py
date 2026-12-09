"""Finite native attachment masks on the caption decoder's token distribution."""
from collections import defaultdict
from itertools import islice, zip_longest
from functools import lru_cache
import numpy as np
from bricknet.graph import _part_info
from port_binding import receiving_port
from e2brick_plus.physics_bricknet import collider_geometry
from world import RES
from time import monotonic

import bricknet
from bricknet.tree import i2id, ParseError, parse_node
import torch

from attachments import catalogue, GEOMETRY_LIMIT, key
from common import N
from controller import CheckedStep, Offer, check_step, realize, rotated_start
from startup import seed_for
from relations import allows_host, score_action, support_relation


def interleave(groups):
    for row in zip_longest(*groups):
        yield from (item for item in row if item is not None)


@lru_cache(maxsize=4096)
def connector_directions(part_id):
    frames = _part_info(part_id).frames
    stem = bricknet.load_catalog().id_to_stem[part_id]
    vertices, _ = collider_geometry(str(RES/"cvx"/(stem+".cvx.obj")))
    centre = (vertices.min(axis=0)+vertices.max(axis=0))/2
    # Studs and holes can share a frame axis. Orient it toward the port face.
    axes = frames[:, :3, 1]
    projections = np.sum(axes * (frames[:, :3, 3]-centre), axis=1)
    return axes * np.sign(np.where(abs(projections)<1e-6, 0., projections))[:,None]


class Decoder:
    def __init__(self, model, tokenizer, mode, empirical=None, *, ground_relation=False, pair_menu=catalogue,
                 relation_for=support_relation, native_first=False):
        self.native_first = native_first
        self.checked_memory = None
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode
        self.empirical = empirical or {}
        self.ground_relation = ground_relation
        self.relation_for = relation_for
        self.pair_menu = pair_menu
        self.seed = 0
        self.catalog = bricknet.load_catalog()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def draft(self, caption, state, seed, limit):
        self.seed = seed_for(f"{seed}/{caption}", state.text)
        constrained = self.mode not in {"native", "rejection"} and not self.native_first
        width = min(limit, 2) if constrained and state.depth else limit
        return N.proposals(self.model, self.tokenizer, caption, state.text, self.seed, width=width,
                           lines=1 if constrained else None)

    @torch.inference_mode()
    def sample(self, context, texts, seed, ledger):
        """Sample each next token from the outgoing edges of the finite trie."""
        options = {tuple(self.encode(text)): text for text in texts}
        if not options:
            raise ValueError("Cannot sample an empty attachment menu")
        if len(options) == 1:
            return next(iter(options.values()))
        tick = monotonic()
        length = max(map(len, options))
        seqs = list(options)
        pad = self.tokenizer.eos_token_id
        ids = torch.tensor([context + list(seq) + [pad] * (length - len(seq)) for seq in seqs],
                           device=self.model.device)
        logits = self.model(ids, use_cache=False).logits[:, len(context) - 1:-1]
        generator = torch.Generator(device=ids.device).manual_seed(seed)
        remaining = list(range(len(seqs)))
        for depth in range(length):
            active = [i for i in remaining if depth < len(seqs[i])]
            if not active:
                break
            choices = sorted({seqs[i][depth] for i in active})
            dist = logits[active[0], depth, choices].float().softmax(0)
            chosen = choices[int(torch.multinomial(dist, 1, generator=generator))]
            remaining = [i for i in active if seqs[i][depth] == chosen]
            if len(remaining) == 1:
                break
        ledger.mask_forwards += 1
        ledger.decoder_seconds += monotonic() - tick
        return options[seqs[remaining[0]]]

    def candidates(self, host, child, empirical):
        relative = self.pair_menu(host, child)[:GEOMETRY_LIMIT]
        if not empirical:
            return iter(relative)
        extra = self.empirical.get(key(host, child), ())
        return iter(dict.fromkeys(interleave((relative, extra))))

    def ordered_commands(self, state, host, child, empirical):
        host_id = state.graph.part_ids[host]
        commands = self.candidates(host_id, child, empirical)
        if not self.native_first:
            yield from commands
            return
        world = connector_directions(host_id) @ state.graph.transforms[host,:3,:3].T
        groups = defaultdict(lambda: defaultdict(list))
        for cmd in commands:
            port = receiving_port(cmd, host_id)
            axis = world[port]
            vertical = axis[1] / max(np.linalg.norm(axis), 1e-12)
            direction = 0 if vertical < -.5 else 2 if vertical > .5 else 1
            fields = cmd.split()
            subtype = tuple(fields[:2] if fields[0] in {"stud","axle"} else fields[:3])
            groups[direction, subtype][port].append(cmd)
        yield from interleave([interleave(groups[k].values()) for k in sorted(groups)])

    def checked_choice(self, caption, state, batch, ledger, stage):
        """Filter before admission to the queue; bill failed native trials and return a bound receipt."""
        rotation = state.rotation if state.depth else ledger.root_rotation
        if rotation is None:
            rotation = np.eye(3)
        record = dict(mode="native_first", stage=stage, prefix=state.text, attempts=[])
        ledger.menus.append(record)
        relation = self.relation_for(caption) if self.ground_relation else None
        placed = [s.partition(" ")[2] for s in state.text.splitlines() if "|" in s]
        tried = set()
        declarations = {}
        for index,row in enumerate(batch):
            if not ledger.available():
                return None
            text = row["text"]
            if state.depth and "\n" in text:
                declaration = text.splitlines()[0]+"\n"
                declarations[declaration] = dict(complete=True,text=declaration)
            if not row["complete"]:
                continue
            try:
                conflict = score_action(relation,text,placed) is False
            except (IndexError, ValueError):
                conflict = True
            if conflict:
                record["attempts"].append(dict(action=text,rank=index+1,reason="required_host_conflict"))
                continue
            tried.add(text)
            candidate, receipt = check_step(state,text,rotation,ledger,mechanics=ledger.mechanics)
            record["attempts"].append(dict(receipt,rank=index+1,source="native"))
            if candidate is not None:
                return Offer((text,), "native"), CheckedStep(state,candidate,receipt)
        if ledger.root_select and state.depth == 1 and stage == "primary":
            rotated = rotated_start(state, record["attempts"], ledger)
            if rotated is not None:
                return rotated
        if self.checked_memory and self.checked_memory.timing=="early":
            candidate=self.checked_memory.choose(self,caption,state,ledger,stage,tried)
            if candidate is not None:return candidate
        if state.depth:
            for offer, candidate in self.menu(caption,state,declarations.values(),ledger,exclude=tried):
                if (ledger.checks >= ledger.check_limit or monotonic() >= ledger.deadline
                        or (ledger.separate_screening and ledger.placements >= ledger.placement_limit)):
                    break
                action, = offer.actions
                child,receipt = check_step(state,action,rotation,ledger,mechanics=ledger.mechanics,prepared=candidate)
                record["attempts"].append(dict(receipt,source="catalogue_rescue"))
                if child is not None:
                    return Offer((action,), "catalogue_rescue"), CheckedStep(state,child,receipt)
        if self.checked_memory and self.checked_memory.timing=="late":
            return self.checked_memory.choose(self,caption,state,ledger,stage,tried)
        return None

    def menu(self, caption, state, batch, ledger, *, exclude=()):
        if not state.depth or self.mode in {"native", "rejection"}:
            for row in batch:
                if row["complete"]:
                    yield Offer((row["text"],), "native"), None
                    if self.mode == "native":
                        break
            return
        current = bricknet.parse_sample(state.text, self.catalog).tree
        for i, row in enumerate(batch):
            if not row["complete"] or not ledger.available():
                continue
            declaration = row["text"]
            try:
                part = parse_node(declaration.splitlines()[0], self.catalog)
            except (ParseError, ValueError):
                continue
            context = self.encode(caption) + self.encode("\n") + self.encode(state.text) + self.encode(declaration)
            host_ids = list(range(state.depth))
            veto = self.mode == "veto"
            empirical = self.mode in {"observed", "veto"}
            relation = self.relation_for(caption) if self.ground_relation else None
            if relation is not None:
                placed_names = [f"{self.catalog.id_to_name[p.part_id]} | {self.catalog.code_to_color[p.color]}"
                                for p in current.parts]
                declared = declaration.splitlines()[0].partition(" ")[2]
                host_ids = [h for h in host_ids
                            if allows_host(relation, declared, h, placed_names)]
                if not host_ids:
                    ledger.menus.append(dict(part=declaration, mode=self.mode, stop="required_host_unavailable"))
                    continue
            if not veto:
                chosen = self.sample(context, [i2id(h) for h in host_ids], self.seed + i, ledger)
                host_ids = [h for h in host_ids if i2id(h) == chosen]
            by_host = defaultdict(list)
            stats = dict(part=declaration, mode=self.mode, hosts=host_ids, screened=0, survived=0)
            ledger.menus.append(stats)
            def host_commands(host, parts):
                for command in self.ordered_commands(state, host, part.part_id, empirical):
                    yield f"{i2id(host)} {command}\n"
            menu = interleave([host_commands(host, current.parts) for host in host_ids])
            if exclude:
                menu = (line for line in menu if declaration + line not in exclude)
            for line in islice(menu, 12):
                if not ledger.available():
                    break
                if not ledger.separate_screening:
                    ledger.placements += 1
                ledger.geometry_calls += 1
                stats["screened"] += 1
                if self.native_first:
                    stats.setdefault("screened_commands", []).append(line)
                candidate, reason = realize(state, declaration + line, state.rotation)
                if candidate is not None:
                    stats["survived"] += 1
                    by_host[line.split(" ", 1)[0]].append((line, candidate))
                else:
                    failures = stats.setdefault("failures", {})
                    failures[reason] = failures.get(reason, 0) + 1
            if not by_host:
                stats["stop"] = "empty_attachment_menu"
                continue
            lines = dict(entry for subset in by_host.values() for entry in subset)
            chosen = self.sample(context, list(lines), self.seed + i + 17, ledger)
            stats["chosen"] = chosen
            yield Offer((declaration + chosen,), self.mode), lines[chosen]

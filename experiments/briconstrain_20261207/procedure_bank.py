"""Checked training recipes and a two-placement search shared by all revised arms."""
from collections import defaultdict
import json
from time import monotonic

from bricknet.tree import id2i
from checked_io import save
from controller import Offer, realize, sample_batch
from port_binding import bind_action
from procedure_model import steps
from recipes import mapped, name, words
from relations import score_action, support_relation


def build(out):
    from experiments.briconstrain_20261207.fit import VERIFIED
    data = json.loads((out / "training_examples.json").read_text())
    eligible = {r["family"] for r in data["examples"]}
    source_rows = defaultdict(list)
    for row in map(json.loads, (VERIFIED / "adapter_rows.jsonl").open()):
        if row["family"] in eligible:
            source_rows[row["family"]].append(row)
    single, linked = extract_records({family: rows[0] for family, rows in source_rows.items()})
    assert linked and single
    path = out / "procedure_bank.json"
    save(path, dict(single=list(single.values()), linked=list(linked.values()), families=len(source_rows)))


def extract_records(sources):
    single, linked = {}, {}
    for family, row in sorted(sources.items()):
        path = steps(row["program"])
        pieces = [action.splitlines()[0] for action in path]
        for i, action in enumerate(path[1:], 1):
            binding = action.splitlines()[1]
            parent, command = binding.split(" ", 1)
            anchor = name(pieces[id2i(parent)])
            piece = pieces[i].split(" ", 1)[1]
            record = dict(anchor=anchor, steps=[piece], commands=[command], parents=[-1],
                          family=family, caption=row["caption"], offset=i)
            single[(family, anchor, piece, command)] = record
            if i + 1 < len(path):
                next_parent, next_command = path[i + 1].splitlines()[1].split(" ", 1)
                if id2i(next_parent) == i:
                    next_piece = pieces[i + 1].split(" ", 1)[1]
                    linked[(family, anchor, piece, command, next_piece, next_command)] = dict(
                        record, steps=[piece, next_piece], commands=[command, next_command], parents=[-1, 0])
    return single, linked


def prepare_sequence(seq, state, relation, ledger, fresh_candidates, row):
    current = state
    ready = []
    bound = []
    for saved_action in seq:
        if not ledger.available():
            break
        action, scanned = bind_action(saved_action, current, fresh_candidates)
        row["symbolic_bindings"] = row.get("symbolic_bindings", 0) + scanned
        if action is None:
            row["outcome"] = "no_available_binding"
            break
        bound.append(action)
        if score_action(relation, action, [
                line.partition(" ")[2] for line in current.text.splitlines() if "|" in line]) is False:
            row["outcome"] = "required_host_conflict"
            break
        ledger.placements += 1
        ledger.geometry_calls += 1
        current, reason = realize(current, action, state.rotation)
        if current is None:
            row["outcome"] = reason
            break
        ready.append(current)
    if fresh_candidates is not None:
        row["bound_actions"] = list(bound)
    return tuple(bound), tuple(ready)


class Retrieval:
    def __init__(self, records, *, fresh_candidates=None, relation_for=support_relation, require_drafted_part=False):
        self.require_drafted_part = require_drafted_part
        self.relation_for = relation_for
        self.fresh_candidates = fresh_candidates
        self.by_anchor = defaultdict(list)
        for record in records:
            self.by_anchor[record["anchor"]].append((record, words(record["caption"])))

    def first(self, caption, state, ledger, seen, *, batch=()):
        started = monotonic()
        try:
            return self._first(caption, state, ledger, seen, batch)
        finally:
            ledger.retrieval_seconds += monotonic() - started

    def ranked(self, caption, state):
        caption_words = words(caption)
        placed = [name(x) for x in state.text.splitlines() if "|" in x]
        candidates = []
        for anchor in sorted(set(placed)):
            for record, tokens in self.by_anchor.get(anchor, ()):
                shared = len(caption_words & tokens)
                if shared:
                    candidates.append((shared / len(caption_words | tokens), record))
        candidates.sort(key=lambda pair: (-pair[0], pair[1]["family"], pair[1]["offset"]))
        return candidates

    def _first(self, caption, state, ledger, seen, batch):
        candidates = self.ranked(caption, state)
        relation = self.relation_for(caption)
        audit = dict(mode="retrieval", ranked=len(candidates), results=[])
        ledger.menus.append(audit)
        attempts = 0
        mapped_actions = set()
        if self.require_drafted_part:
            drafted = {row["text"].splitlines()[0].partition(" ")[2]
                       for row in batch if row["complete"] and row["text"].strip()}
            audit.update(drafted_parts=sorted(drafted), skipped_part_mismatch=0)
        for rank, (rank_score, record) in enumerate(candidates[:32]):
            if self.require_drafted_part and record["steps"][0] not in drafted:
                audit["skipped_part_mismatch"] += 1
                continue
            for seq in mapped(record, state.text):
                seq = tuple(seq)
                if state.depth + len(seq) > ledger.depth_limit:
                    continue
                if attempts >= 4 or not ledger.available():
                    return None
                attempts += 1
                row = dict(rank=rank + 1, score=rank_score, actions=seq, family=record["family"])
                audit["results"].append(row)
                if self.fresh_candidates is None and (seq in seen or seq in mapped_actions):
                    row["outcome"] = "duplicate"
                    continue
                if self.fresh_candidates is None:
                    mapped_actions.add(seq)
                bound, ready = prepare_sequence(seq, state, relation, ledger, self.fresh_candidates, row)
                if len(ready) == len(seq):
                    concrete = tuple(bound)
                    if self.fresh_candidates is not None and (concrete in seen or concrete in mapped_actions):
                        row["outcome"] = "duplicate"
                        continue
                    mapped_actions.add(concrete)
                    row["outcome"] = "offered"
                    return Offer(concrete, "linked_donor" if len(seq) == 2 else "single_donor",
                                 record["family"]), tuple(ready)
        return None


class Lookahead:
    def __init__(self, decoder, followup, retrieval, seed, *, linked=None):
        self.decoder = decoder
        self.followup = followup
        self.retrieval = retrieval
        self.linked = linked
        self.seed = seed

    def pair(self, caption, state, pick, ledger):
        offer, prepared = pick
        if prepared is None or state.depth + 2 > ledger.depth_limit:
            return pick
        ready = prepared[0] if isinstance(prepared, tuple) else prepared
        limit = min(2, ledger.draw_limit - ledger.draws, ledger.placement_limit - ledger.placements)
        if limit <= 0 or not ledger.available():
            return pick
        started = monotonic()
        draft = self.followup.draft(caption, ready, self.seed, limit)
        ledger.decoder_seconds += monotonic() - started
        ledger.model_calls += 1
        ledger.draws += len(draft)
        if not draft or draft[0].get("eos"):
            return pick
        ahead = next(self.followup.menu(caption, ready, draft, ledger), None)
        if self.retrieval is not None:
            alternative = self.retrieval.first(caption, ready, ledger, {ahead[0].actions} if ahead else set(), batch=draft)
            if alternative is not None:
                ahead = alternative
        if ahead is None:
            return pick
        future, verified = ahead
        if isinstance(verified, tuple):
            verified, = verified
        source = offer.source if not future.donor else "chained_donor"
        return Offer(offer.actions + future.actions, source, offer.donor or future.donor), (ready, verified)

    def checked_catalogue(self, caption, state, batch, ledger):
        first = self.decoder.checked_choice(caption,state,batch,ledger,"primary")
        if first is None:
            return
        offer, ready = first
        if offer.source == "rotated_start":
            yield offer, ready
            return
        memory=self.decoder.checked_memory
        if memory and memory.continuation is not None:
            second,family=memory.continuation
            memory.continuation=None
            if second is not None:
                yield Offer(offer.actions+(second.receipt["action"],),"linked_memory",family),(ready,second)
                return
            # Keep the independently qualified first step eligible for ordinary follow-up.
            offer = Offer(offer.actions, "partial_memory", family)
        limit = ledger.batch_limit()
        if not state.depth or ready.state.depth == ledger.depth_limit or limit <= 0 or not ledger.available():
            yield offer, (ready,)
            return
        if ledger.record_draws:
            draft = sample_batch(self.followup.draft, caption, ready.state, self.seed, limit, ledger)
        else:
            started = monotonic()
            draft = self.followup.draft(caption,ready.state,self.seed,limit)
            ledger.decoder_seconds += monotonic()-started
            ledger.model_calls += 1
            ledger.draws += len(draft)
        eos = bool(draft and draft[0].get("eos"))
        second = None if eos else self.followup.checked_choice(caption,ready.state,draft,ledger,"lookahead")
        if second is None:
            reason = "eos" if eos else ("candidate_pool_exhausted" if ledger.available() else "budget")
            # Give an explicit outstanding caption requirement its normal next turn.
            terminal = None if self.decoder.relation_for(caption) else reason
            yield Offer(offer.actions,offer.source,stop_after=terminal), (ready,)
            return
        next_offer, next_ready = second
        yield Offer(offer.actions+next_offer.actions,offer.source+"+"+next_offer.source), (ready,next_ready)

    def menu(self, caption, state, batch, ledger):
        if self.decoder.native_first:
            yield from self.checked_catalogue(caption,state,batch,ledger)
            return
        ordinary = self.decoder.menu(caption, state, batch, ledger)
        if state.depth == 0:
            yield from ordinary
            return
        first = next(ordinary, None)
        if self.retrieval is not None:
            ordinary_seqs = {first[0].actions} if first else set()
            donor = self.linked.first(caption, state, ledger, ordinary_seqs, batch=batch) if self.linked else None
            if donor is None:
                donor = self.retrieval.first(caption, state, ledger, ordinary_seqs, batch=batch)
            if donor is not None:
                replacement = donor if len(donor[0].actions) == 2 else self.pair(caption, state, donor, ledger)
                yield replacement
                # The donor uses the first ordinary opportunity. Remaining ordinary offers
                # follow the same ordering and fallback procedure in every arm.
                first = next(ordinary, None)
        if first is not None:
            branch = self.pair(caption, state, first, ledger)
            yield branch
            if len(branch[0].actions) == 2:
                yield first
        yield from ordinary

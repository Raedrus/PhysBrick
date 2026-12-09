"""Caption and placed-prefix entry point for the revised native generator."""
import argparse
import json
from pathlib import Path

import bricknet

from checked_io import save
from relations import support_relation
from controller import generate, model_proposer, replay


def write_endpoint(path, state, result, *, mechanics=True):
    write_record(path, state.graph, result, mechanics=mechanics)


def write_record(path, graph, result, *, mechanics=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if result["depth"]:
        independently, receipts = replay(result["program"], result["rotation"], mechanics=mechanics)
        if independently is None or independently.depth != result["depth"]:
            raise RuntimeError("Independent replay rejected a committed endpoint")
        result["replay"] = receipts
        cad = bricknet.graph_to_ldr(graph)
        if bricknet.graph_to_ldr(independently.graph) != cad:
            raise RuntimeError("Independent replay disagrees with the exported CAD")
        path.with_suffix(".ldr").write_text(cad)
    else:
        path.with_suffix(".ldr").unlink(missing_ok=True)
    save(path, result)


def policy_for(model, tokenizer, arm, table, bank, seed, *, revision=False, pair_menu=None, binding="mapped",
               relation_for=support_relation, require_drafted_part=False, native_first=False, memory_timing="early"):
    from decoding import Decoder
    from procedure_bank import Lookahead, Retrieval

    if native_first and arm not in {"catalogue","sequence","one_step"}:
        raise ValueError("Native-first requires a catalogue-based arm")
    native = arm == "native"
    options = {} if pair_menu is None else {"pair_menu": pair_menu}
    options["relation_for"] = relation_for
    options["native_first"] = native_first
    main = Decoder(model, tokenizer, "rejection" if native else "veto", table,
                   ground_relation=not native, **options)
    if native:
        return main.draft, main.menu, None
    follow = Decoder(model, tokenizer, "veto", table, ground_relation=True, **options)
    retrieval = Retrieval(bank["single"], relation_for=relation_for, require_drafted_part=require_drafted_part) if arm in {"sequence", "one_step"} else None
    if binding not in {"mapped", "fresh"} or (binding == "fresh" and arm != "sequence"):
        raise ValueError("Fresh port binding applies to linked sequence offers")
    linked = None
    if arm == "sequence":
        linked = Retrieval(bank["linked"], fresh_candidates=main.candidates if binding == "fresh" else None,
                           relation_for=relation_for, require_drafted_part=require_drafted_part)
    if native_first and retrieval:
        from checked_memory import CheckedMemory
        if memory_timing not in {"early","late"} or binding!="mapped":
            raise ValueError("Checked memory requires mapped early or late retrieval")
        main.checked_memory=follow.checked_memory=CheckedMemory(retrieval,linked,memory_timing)
    search = Lookahead(main, follow, retrieval, seed, linked=linked)
    if revision:
        from itertools import chain
        from required_support import RequiredSupport
        requirement = RequiredSupport(main)
        def menu(caption, state, batch, ledger):
            return chain(requirement.offers(caption, state, ledger), search.menu(caption, state, batch, ledger))
        return main.draft, menu, requirement.pending
    return main.draft, search.menu, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caption")
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--offers", type=Path, help="Fixed native candidate sequences for diagnostic replay")
    parser.add_argument("--mode", choices=("native", "catalogue", "one_step", "sequence"), default="native")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--revision", action="store_true", help="Reserve bounded offers for named supported parts")
    parser.add_argument("--joint-profiles", type=Path, help="TRAIN-only pose profiles for the revised pair menu")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--native-first", action="store_true", help="Use checked native actions and diversified catalogue rescue")
    parser.add_argument("--root-select", action="store_true", help="Try alternative frames after a floor-rejected first attachment")
    parser.add_argument("--procedure-bank", type=Path)
    parser.add_argument("--memory-timing",choices=("early","late"),default="early")
    args = parser.parse_args()
    if args.native_first and (args.mode not in {"catalogue","sequence","one_step"} or args.offers):
        parser.error("--native-first requires a model-based catalogue arm")
    if args.root_select and (not args.native_first or args.prefix):
        parser.error("--root-select requires --native-first and an empty start")
    if args.offers:
        data = json.loads(args.offers.read_text())
        from controller import Offer
        def forced(caption, state, batch, ledger):
            return [(Offer(tuple(actions), name), None) for name, actions in data["offers"].items()]
        proposer = lambda *unused: [{"complete": False}] * len(data["offers"])
        policy = forced
        caption = data["caption"]
        prefix = data["prefix"]
        settings = {"depth_limit": data["depth"], "queue_limit": len(data["offers"])}
    else:
        if not args.caption:
            parser.error("--caption is required for model generation")
        from common import decoder
        model, tokenizer = decoder()
        if args.adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).merge_and_unload().eval()
        if args.mode == "native":
            proposer, policy = model_proposer(model, tokenizer), None
            pending = None
        else:
            if args.artifacts is None:
                parser.error("--artifacts must point to the attachment table and checked bank")
            table = json.loads((args.artifacts / "attachment_table.json").read_text())
            bank = {} if args.mode == "catalogue" else json.loads((args.procedure_bank or args.artifacts / "procedure_bank.json").read_text())
            pair_menu = None
            if args.joint_profiles:
                from joint_coverage import JointMenus
                pair_menu = JointMenus(json.loads(args.joint_profiles.read_text())).get
            proposer, policy, pending = policy_for(
                model, tokenizer, args.mode, table, bank, args.seed,
                revision=args.revision, pair_menu=pair_menu, native_first=args.native_first,memory_timing=args.memory_timing)
        caption = args.caption
        prefix = args.prefix.read_text() if args.prefix else ""
        settings = {"pending_requirement": pending, "root_select": args.root_select}
    state, result = generate(caption, proposer, prefix=prefix, policy=policy, seed=args.seed, **settings)
    result["caption"] = caption
    result["candidate_source"] = "fixed_diagnostic" if args.offers else "model"
    result["mode"] = args.mode
    result["seed"] = args.seed
    result["revision"] = args.revision
    if args.native_first:
        result["native_first"] = True
    if args.root_select:
        result["root_select"] = True
    write_endpoint(args.out, state, result)
    print(args.out, result["depth"], result["stop"])


if __name__ == "__main__":
    main()

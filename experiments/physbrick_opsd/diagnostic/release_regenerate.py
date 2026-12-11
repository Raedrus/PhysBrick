"""Test bounded parse-triggered and geometry-triggered stock BrickNet regeneration."""

import argparse
import json
from pathlib import Path

import torch

from e2brick_plus.dataset import sha256
from e2brick_plus.opsd.controller import seed_for
from e2brick_plus.opsd.models import MODEL_PRESETS, _resolve_repo_path, load_base_model
from e2brick_plus.opsd.prompts import build_prompt_ids
from experiments.physbrick_opsd.diagnostic.release_native import native_draw, write_json
from experiments.physbrick_opsd.diagnostic.release_replay import raw_and_geometry


def parses(draw):
    return draw["parsed_parts"] > 0 and draw["parse_error"] is None


def fits_geometry(draw):
    return (parses(draw) and draw["stop_reason"] == "eos" and draw["first_geometry_reject"] is None
            and draw["geometry_parts"] == draw["parsed_parts"] == draw["proposed_parts"])


def choose_runs(draws):
    parse_choice = next((i for i, draw in enumerate(draws) if parses(draw)), None)
    geometry_choice = next((i for i, draw in enumerate(draws) if fits_geometry(draw)), None)
    best_prefix = max(range(len(draws)), key=lambda i: (draws[i]["geometry_parts"], -i))
    return {"parse_retry": parse_choice, "geometry_retry": geometry_choice, "geometry_fallback_for_review": best_prefix}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline_manifest", type=Path)
    cli.add_argument("--max-retries", type=int, default=2)
    args = cli.parse_args()
    if args.max_retries < 1:
        cli.error("Regeneration needs at least one retry")
    baseline_folder = args.baseline_manifest.parent
    out = baseline_folder.parent / "stock_4b_regeneration_20261211"
    baseline = json.loads(args.baseline_manifest.read_text())
    protocol = {
        "version": 1, "baseline": str(args.baseline_manifest), "baseline_sha256": sha256(args.baseline_manifest),
        "cases": baseline["cases"], "checkpoint": baseline["checkpoint"], "budgets": baseline["budgets"],
        "max_retries": args.max_retries,
        "retry_seed": "SHA-derived from the frozen case ID, baseline seed and retry index.",
        "parse_retry": "Use the first nonempty fully parseable stock sequence. Reuse the saved first draw.",
        "geometry_retry": "Use the first natural-EOS sequence passing every shared geometry step. Reuse the same retry stream.",
        "fallback": "Keep the longest geometry-valid prefix for visual review when no full geometry sequence survives. Break ties by draw order.",
        "code_sha256": {str(p): sha256(p) for p in (Path(__file__), Path(__file__).with_name("release_native.py"),
                                                    Path(__file__).with_name("release_replay.py"))},
    }
    manifest = out / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Regeneration protocol differs from the existing receipt")
    else:
        write_json(manifest, protocol)

    preset = MODEL_PRESETS["4b"]
    local = [_resolve_repo_path(repo).resolve() for repo in (preset["base_repo"], *preset["adapters"])]
    assert local == [Path(row["path"]).resolve() for row in protocol["checkpoint"]["merge_order"]]
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_base_model("4b")
    eos_ids = protocol["checkpoint"]["generation_eos_token_ids"]
    assert model.generation_config.eos_token_id == eos_ids
    budget = dict(protocol["budgets"]["native"])
    budget["seconds"] = budget["wall_seconds_after_model_load"]
    for case in protocol["cases"]:
        cid = case["id"]
        for seed in case["seeds"]:
            name = f"{cid}_s{seed}"
            dest = out / "runs" / f"{name}.json"
            if dest.exists():
                continue
            original_name = baseline_folder / "replays" / f"{name}.json"
            original = json.loads(original_name.read_text())
            original["retry_index"] = 0
            original["draw_seed"] = seed
            original["receipt_path"] = str(original_name)
            original["native_path"] = str(baseline_folder / "native" / f"{name}.json")
            draws = [original]
            if not fits_geometry(original):
                prompt = build_prompt_ids(tokenizer, case["caption"], None, "")
                for retry in range(1, args.max_retries + 1):
                    raw_path = out / "retry_native" / f"{name}_r{retry}.json"
                    if raw_path.is_file():
                        draw = json.loads(raw_path.read_text())
                    else:
                        new_seed = seed_for(f"stock-regeneration-v1/{seed}/{retry}", cid)
                        sample = native_draw(model, tokenizer, prompt, new_seed, budget, eos_ids)
                        _, _, draw = raw_and_geometry(sample["text"], protocol["budgets"]["geometry"])
                        draw.update(case_id=cid, seed=seed, draw_seed=new_seed, retry_index=retry,
                                    native_path=str(raw_path), **sample)
                        write_json(raw_path, draw)
                        print(name, retry, "parsed", draw["parsed_parts"], "geometry", draw["geometry_parts"],
                              "full", fits_geometry(draw), "seconds", round(draw["model_seconds"], 1), flush=True)
                    draws.append(draw)
                    if fits_geometry(draw):
                        break
            metadata = [{k: v for k, v in draw.items() if k not in ("text", "token_ids", "strict")} for draw in draws]
            write_json(dest, {"case_id": cid, "seed": seed, "draws": metadata, "choices": choose_runs(draws)})
            print(name, "selected", choose_runs(draws), flush=True)


if __name__ == "__main__":
    main()

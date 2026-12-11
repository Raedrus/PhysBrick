"""Freeze protected-cohort-disjoint official prompts and sample stock BrickNet 4B."""

import argparse
import io
import json
import lzma
from pathlib import Path
from time import monotonic
import zipfile

import bricknet
import numpy as np
import torch

from e2brick_plus.dataset import sha256
from e2brick_plus.opsd.models import MODEL_PRESETS, _resolve_repo_path, load_base_model
from experiments.physbrick_opsd.diagnostic.release_native import write_json


ARCHIVE = Path("bricknet-release.zip")
SCOPE_MIN_PARTS = 16
MAX_GENERATION_TOKENS = 4096
MAX_DRAWS = 8
BATCH_SIZE = 32
SEED = 20261211


def enroll(out):
    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open("bricknet-release/val.npz.xz") as f, lzma.open(f, "rb") as decompressed:
            with np.load(io.BytesIO(decompressed.read()), allow_pickle=False) as arrays:
                sizes = np.diff(arrays["node_ptr"])
        eligible = {int(i) for i in np.flatnonzero(sizes >= SCOPE_MIN_PARTS)}
        cases = []
        with archive.open("bricknet-release/captions_val.jsonl.xz") as f, lzma.open(f, "rt", encoding="utf-8") as rows:
            for idx, line in enumerate(rows):
                if idx not in eligible:
                    continue
                row = json.loads(line)
                if row["id"] != idx:
                    raise ValueError("Validation caption order no longer matches graph rows")
                cases.append({"id": str(row["id"]), "official_row": idx, "caption": row["caption"],
                              "reference_parts": int(sizes[idx])})
    assert len(sizes) == 512 and len(cases) == len(eligible)
    models = MODEL_PRESETS["4b"]
    checkpoint = [{"repo": repo, "path": str(path), "revision": path.name}
                  for repo in (models["base_repo"], *models["adapters"]) for path in [_resolve_repo_path(repo)]]
    payload = {"version": 1, "source_archive": str(ARCHIVE), "source_members": ["val.npz.xz", "captions_val.jsonl.xz"],
               "official_prompts": len(sizes), "eligible_prompts": len(cases), "minimum_reference_parts": SCOPE_MIN_PARTS,
               "protection": "Sealed enrollment limits source designs to at most 12 parts. At 16 or more parts, even perfect subset inventory containment gives Jaccard at most 12/16 = 0.75, below the project's 0.8 near-duplicate threshold. No sealed contents read.",
               "max_new_tokens": MAX_GENERATION_TOKENS, "max_draws_including_parse_retries": MAX_DRAWS,
               "batch_size": BATCH_SIZE, "seed": SEED, "temperature": 1, "top_k": 20, "top_p": .95,
               "checker": "BrickNet 0.1.0 inset triangle meshes", "checkpoint": checkpoint,
               "code_sha256": sha256(__file__), "cases": cases}
    protocol = out / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != payload:
            raise ValueError("Existing benchmark protocol differs")
    else:
        write_json(protocol, payload)
    print(len(cases), "eligible held-out captions of", len(sizes), flush=True)
    return payload


def full_parse(text):
    result = bricknet.parse_sample(text.rstrip("\n") + "\n")
    return len(result.tree.parts), str(result.error) if result.error else None


@torch.inference_mode()
def collect(out, protocol):
    cases = protocol["cases"]
    native = out / "native"
    batches = [(i, cases[i:i + BATCH_SIZE]) for i in range(0, len(cases), BATCH_SIZE)]
    unfinished = [(i, batch) for i, batch in batches if not all((native / f"{c['id']}.json").is_file() for c in batch)]
    if not unfinished:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_base_model("4b")
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    eos = set(model.generation_config.eos_token_id)
    pad = tokenizer.eos_token_id
    for offset, batch in unfinished:
        started = monotonic()
        history = {c["id"]: [] for c in batch}
        open_cases = batch
        for trial in range(MAX_DRAWS):
            if not open_cases:
                break
            encoded = [tokenizer.encode(c["caption"], add_special_tokens=False) + [nl_id] for c in open_cases]
            width = max(map(len, encoded))
            inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids in encoded], device=model.device)
            rng = SEED + offset + trial * 1_000_000
            torch.manual_seed(rng)
            out_tokens = model.generate(inputs, attention_mask=(inputs != pad).long(), do_sample=True,
                                        temperature=protocol["temperature"], top_k=protocol["top_k"], top_p=protocol["top_p"],
                                        max_new_tokens=MAX_GENERATION_TOKENS, pad_token_id=pad)
            pending = []
            for c, generated in zip(open_cases, out_tokens[:, width:].tolist(), strict=True):
                first_eos = next((i for i, token in enumerate(generated) if token in eos), None)
                kept = generated if first_eos is None else generated[:first_eos+1]
                text = tokenizer.decode(kept, skip_special_tokens=True)
                pieces, error = full_parse(text)
                rec = {"try": trial + 1, "batch_seed": rng, "text": text, "token_ids": kept, "parsed_parts": pieces,
                       "parse_error": error, "stop_reason": "eos" if first_eos is not None else "token_cap"}
                c_id = c["id"]
                history[c_id].append(rec)
                if pieces and error is None:
                    write_json(native / f"{c_id}.json", {**c, "status": "accepted", "accepted": rec, "draws": history[c_id]})
                else:
                    pending.append(c)
            open_cases = pending
            print(f"batch {offset // BATCH_SIZE + 1}/{len(batches)} try {trial + 1}: {len(open_cases)} parse retries pending after {monotonic() - started:.1f}s", flush=True)
        for c in open_cases:
            write_json(native / f"{c['id']}.json", {**c, "status": "parse_retries_exhausted", "accepted": None, "draws": history[c["id"]]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    protocol = enroll(args.output)
    if not args.freeze_only:
        collect(args.output, protocol)


if __name__ == "__main__":
    main()

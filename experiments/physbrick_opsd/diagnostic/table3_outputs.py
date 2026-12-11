"""Check raw Table 3 generations, render eight views, and stage the released scorers."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
from time import sleep


VIEWS = 8
RELEASE_CHECKER = "0.1.0"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def check(out, case):
    import bricknet
    from bricknet.score import check_tree

    if bricknet.__version__ != RELEASE_CHECKER:
        raise RuntimeError(f"Need BrickNet {RELEASE_CHECKER}, imported {bricknet.__file__}")
    case_id = case["id"]
    sample = read_json(out / "native" / f"{case_id}.json")
    record = {"id": case_id, "status": sample["status"], "draws": len(sample["draws"])}
    if sample["status"] != "accepted":
        return record
    accepted = sample["accepted"]
    text = accepted["text"].rstrip("\n") + "\n"
    parsed = bricknet.parse_sample(text)
    if parsed.error or len(parsed.tree.parts) != accepted["parsed_parts"]:
        raise ValueError(f"Released parser disagreed on held-out row {case_id}")
    parts = len(parsed.tree.parts)
    ldr = bricknet.graph_to_ldr(bricknet.tree_to_graph(parsed.tree))
    # Preserve the whole decoded sample, including every colliding placement.
    (out / "cad" / f"sample_{case_id}.ldr").write_text(ldr)
    try:
        collisions = check_tree(parsed.tree)
        return {**record, "parts": parts, "collisions": collisions, "first_collision": min(collisions, default=None)}
    except FileNotFoundError as error:
        return {**record, "parts": parts, "collisions": None, "missing_mesh": str(error)}


def render(out, case, glb, samples, device):
    import bpy
    from bricknet_render.render import RenderOptions, build_scene, configure_output, render_views

    case_id = case["id"]
    key = f"sample_{case_id}"
    path = out / "cad" / f"{key}.ldr"
    checked = read_json(out / "checker" / f"{case_id}.json")
    if checked["status"] != "accepted":
        return {"id": case_id, "status": checked["status"], "views": []}
    options = RenderOptions(
        ldr_path=str(path), out_dir=str(out / "views" / key), glb_dir=str(glb),
        views=VIEWS, samples=samples, device=device,
    )
    try:
        build_scene(options)
    except FileNotFoundError as error:
        return {"id": case_id, "status": "missing_render_mesh", "error": str(error), "views": []}
    # Blender can reuse its scene data across the eight stills of this assembly.
    bpy.context.scene.render.use_persistent_data = True
    configure_output(options)
    paths = render_views(options)
    if len(paths) != VIEWS or not all(path.is_file() for path in paths):
        raise RuntimeError(f"Incomplete views for held-out row {case_id}")
    return {"id": case_id, "status": "rendered", "views": [str(path.relative_to(out)) for path in paths]}


def watch(out, cases, task, prerequisite, process):
    state = out / task
    state.mkdir(parents=True, exist_ok=True)
    outstanding = [case for case in cases if not (state / f"{case['id']}.json").exists()]
    while outstanding:
        available = [case for case in outstanding if (out / prerequisite / f"{case['id']}.json").exists()]
        if not available:
            sleep(3)
            continue
        for case in available:
            result = process(case)
            write_json(state / f"{case['id']}.json", result)
            outstanding.remove(case)
            print(f"{task} val[{case['id']}] {len(cases) - len(outstanding)}/{len(cases)}", flush=True)


def pack(out, cases, tar_dir):
    tar_dir.mkdir(parents=True, exist_ok=True)
    statuses = [read_json(out / "rendered" / f"{case['id']}.json") for case in cases]
    captions = []
    with tarfile.open(tar_dir / "eight_views.tar", "w") as archive:
        for case, status in zip(cases, statuses, strict=True):
            if status["status"] != "rendered":
                continue
            case_id = case["id"]
            key = f"sample_{case_id}"
            captions.append({"id": key, "official_row": case["official_row"], "caption": case["caption"]})
            for view, path in enumerate(status["views"]):
                archive.add(out / path, arcname=f"{key}/{key}_{view:04d}.png")
    (out / "captions_scored.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in captions))
    print(f"{len(captions)} prompts x {VIEWS} views")


def metric(out, tar_dir, name, workers, batch_size, local_model):
    script = Path("vendor/BrickNet/eval") / f"{name}.py"
    spec = importlib.util.spec_from_file_location("released_eval", script)
    module = importlib.util.module_from_spec(spec)
    if name == "vqascore":
        if local_model is None or read_json(local_model / "config.json")["model_type"] != "qwen2_5_vl":
            raise ValueError("VQAScore requires the paper's Qwen2.5-VL checkpoint")
        # The release script uses Qwen2-VL. Match the paper while retaining its scoring code.
        source = script.read_text().replace("Qwen2VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration")
        exec(compile(source, str(script), "exec"), module.__dict__)
    else:
        spec.loader.exec_module(module)
    if local_model:
        if name == "vqascore":
            module.MODEL_ID = str(local_model)
        elif name == "siglip2":
            module.MODEL_NAME = str(local_model)
        else:
            raise ValueError("PE loads the published 'meta' weight tag through the Hugging Face cache")
    sys.argv = [str(script), "--images-dir", str(tar_dir), "--captions-jsonl", str(out / "captions_scored.jsonl"),
                "--out", str(out / f"{name}.jsonl"), "--num-workers", str(workers)]
    if name != "vqascore":
        sys.argv += ["--batch-size", str(batch_size)]
    module.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    renderer = commands.add_parser("render")
    renderer.add_argument("--glb", type=Path, required=True)
    renderer.add_argument("--samples", type=int, required=True)
    renderer.add_argument("--device", default="GPU", choices=("GPU", "CPU"))
    renderer.add_argument("--shards", type=int, default=1)
    renderer.add_argument("--shard", type=int, default=0)
    packing = commands.add_parser("pack")
    packing.add_argument("--tar-dir", type=Path, required=True)
    evaluator = commands.add_parser("metric")
    evaluator.add_argument("name", choices=("vqascore", "pe", "siglip2"))
    evaluator.add_argument("--tar-dir", type=Path, required=True)
    evaluator.add_argument("--workers", type=int, default=2)
    evaluator.add_argument("--batch-size", type=int, default=2)
    evaluator.add_argument("--local-model", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    cases = read_json(out / "protocol.json")["cases"]
    if args.command == "check":
        (out / "cad").mkdir(exist_ok=True)
        watch(out, cases, "checker", "native", lambda case: check(out, case))
    elif args.command == "render":
        import bpy
        from bricknet_render import render as release_renderer

        if not 0 <= args.shard < args.shards:
            raise ValueError("Render shard index is outside the declared shard count")
        renderer_protocol = out / "render_protocol.json"
        protocol = {"views": VIEWS, "samples": args.samples, "resolution": "512x512", "device": args.device,
                    "blender": bpy.app.version_string, "glb_dir": str(args.glb),
                    "renderer_sha256": hashlib.sha256(Path(release_renderer.__file__).read_bytes()).hexdigest()}
        if renderer_protocol.exists():
            if read_json(renderer_protocol) != protocol:
                raise ValueError("Existing render protocol differs")
        else:
            write_json(renderer_protocol, protocol)
        watch(out, cases[args.shard::args.shards], "rendered", "checker",
              lambda case: render(out, case, args.glb, args.samples, args.device))
    elif args.command == "pack":
        pack(out, cases, args.tar_dir)
    else:
        metric(out, args.tar_dir, args.name, args.workers, args.batch_size, args.local_model)


if __name__ == "__main__":
    main()

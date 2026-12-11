"""Render the release diagnostic's raw, geometry, delivery, and supplied-CAD comparisons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from html import escape
from math import atan2, pi
from pathlib import Path

import bricknet
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from experiments.connection_transfer.depth_preview import render_view, triangles
from experiments.physbrick_opsd.diagnostic.release_replay import wheel_mounting


VIEWS = {"end-a": 0, "end-b": pi, "side-a": pi / 2, "side-b": -pi / 2, "top": 0, "quarter": -.55}
STAGES = ("Stock native", "Geometry-valid", "Strict release", "Supplied CAD")


def render_cad(value):
    cad_path, output = value
    output.mkdir(parents=True, exist_ok=True)
    if all((output / f"{label}.png").exists() for label in VIEWS):
        return str(output)
    graph = bricknet.parse_ldr(cad_path.read_text())
    points, colours, owners = triangles(graph)
    _, layout, _ = wheel_mounting(graph)
    if layout is not None:
        _, longitudinal, _, _ = layout
        yaw = atan2(longitudinal[0], longitudinal[2])
        points = points @ Rotation.from_euler("y", -yaw).as_matrix().T
    for label, angle in VIEWS.items():
        mesh = points
        if label == "top":
            mesh = points @ Rotation.from_euler("x", -68, degrees=True).as_matrix().T
        render_view((mesh, colours, owners), angle, 235).save(output / f"{label}.png")
    return str(output)


def read_results(folder, manifest):
    result = []
    for case in manifest["cases"]:
        ref_path = folder / "replays" / f"{case['id']}.json"
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        for seed in case["seeds"]:
            row_path = folder / "replays" / f"{case['id']}_s{seed}.json"
            row = json.loads(row_path.read_text())
            result.append((case, seed, row, ref))
    return result


def stage_assets(folder, row, ref):
    stage_paths = [row["cads"][key] for key in ("native", "geometry", "strict")] + [ref["cads"]["reference"] if ref else None]
    return [(Path(p), folder / "views" / Path(p).parent.name / Path(p).stem) if p else (None, None) for p in stage_paths]


def stage_labels(case, row, ref):
    strict = row["strict"]
    return [f"{row['parsed_parts']} parsed · {row['stop_reason']}", f"{row['geometry_parts']} pieces",
            f"{row['certified_parts']} certified · best prefix {strict.get('max_passed_prefix', 0)}",
            f"{case['reference']['parts']} pieces · best prefix {ref['strict']['max_passed_prefix']}" if ref else "Authored control"]


def overview(folder, runs):
    label_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    main_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    tile_w, tile_h, gutter = 206, 196, 127
    canvas = Image.new("RGB", (gutter + tile_w * 4, 50 + tile_h * len(runs)), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(STAGES):
        draw.text((gutter + col * tile_w + 10, 16), title, font=main_font, fill="#203247")
    for i, (case, seed, row, ref) in enumerate(runs):
        y = 50 + i * tile_h
        draw.text((10, y + 62), f"{case['source_id'] or case['id']}", font=main_font, fill="#203247")
        draw.text((10, y + 91), f"Seed {seed}", font=label_font, fill="#536479")
        for col, ((_, directory), label) in enumerate(zip(stage_assets(folder, row, ref), stage_labels(case, row, ref), strict=True)):
            x = gutter + col * tile_w
            if directory is not None:
                image = Image.open(directory / "quarter.png").resize((160, 160), Image.Resampling.LANCZOS)
                canvas.paste(image, (x + 8, y))
            else:
                draw.text((x + 10, y + 75), "No certified CAD" if col == 2 else "No CAD", font=label_font, fill="#536479")
            draw.text((x + 8, y + 165), label, font=label_font, fill="#203247")
    canvas.save(folder / "comparison.png")


def html_comparison(folder, runs):
    contents = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock BrickNet 4B release diagnostic</title>
<style>
body{font:16px system-ui;background:#f4f6f8;color:#182b40;margin:2rem auto;padding:0 1rem;max-width:1280px}
article{border-top:1px solid #cbd4df;padding:1rem 0}.stages{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}
figure{margin:0;background:white;padding:.65rem}img{width:100%;max-width:235px;display:block;margin:auto}
small{display:block;color:#425771}details{margin-top:.5rem}.views{display:grid;grid-template-columns:repeat(2,1fr);gap:.2rem}
@media(max-width:780px){.stages{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:450px){.stages{grid-template-columns:1fr}}
</style>
<h1>Stock BrickNet 4B release diagnostic</h1><p>One natural-EOS run per seed and caption. Supplied CAD appears in the last column. End views follow the axle direction where it resolves.</p>''']
    for case, seed, row, ref in runs:
        contents.append(f'<article><h2>{escape(case["id"])} · seed {seed}</h2><p>{escape(case["caption"])}</p><div class="stages">')
        assets = stage_assets(folder, row, ref)
        captions = stage_labels(case, row, ref)
        for i, (stage, (_, directory), label) in enumerate(zip(STAGES, assets, captions, strict=True)):
            contents.append(f'<figure><strong>{stage}</strong><small>{escape(label)}</small>')
            if directory:
                path = directory.relative_to(folder).as_posix()
                contents.append(f'<img loading="lazy" src="{path}/quarter.png" alt="{stage}, three-quarter view">')
                contents.append('<details><summary>Other views</summary><div class="views">')
                for view in VIEWS:
                    if view != "quarter":
                        contents.append(f'<div><img loading="lazy" src="{path}/{view}.png" alt="{stage}, {view}"><small>{view}</small></div>')
                contents.append('</div></details>')
            elif i == 2:
                contents.append(f'<p>{escape(row["strict"]["status"].replace("_", " "))}</p>')
            contents.append('</figure>')
        contents.append('</div></article>')
    (folder / "comparison.html").write_text("\n".join(contents) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    folder = args.manifest.parent
    runs = read_results(folder, json.loads(args.manifest.read_text()))
    assets = sorted({(cad, dest) for _, _, row, ref in runs for cad, dest in stage_assets(folder, row, ref) if cad})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(render_cad, assets):
            print(result, flush=True)
    overview(folder, runs)
    html_comparison(folder, runs)


if __name__ == "__main__":
    main()

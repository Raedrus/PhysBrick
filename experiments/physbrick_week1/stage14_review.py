"""Render generated/reference CAD for the qualified EOS caption review."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import pi
from pathlib import Path
import textwrap

import bricknet
from PIL import Image, ImageDraw, ImageFont

from attachments import graphs
from depth_preview import render_view, triangles
from stage11_enroll import Registry, read
from stage14_harvest_pilot import STAGE
from world import realize_graph

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def row_image(args):
    row, reference = args
    path = Path(row["endpoint"]).with_suffix(".ldr")
    models = [triangles(bricknet.parse_ldr(path.read_text()))]
    if reference:
        models.append(triangles(bricknet.parse_ldr(reference)))
    font = ImageFont.truetype(FONT_PATH, 17)
    title = ImageFont.truetype(FONT_PATH, 20)
    lines = textwrap.wrap(row["caption"], 104)
    center = 70 + 22 * len(lines)
    image = Image.new("RGB", (1000, center + 252), "#fafafa")
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), f"{row['case']}/{row['seed']}  ·  {row['depth']} generated / "
              f"{row['reference_parts']} reference parts", font=title, fill="#141414")
    draw.multiline_text((12, 39), "\n".join(lines), font=font, spacing=3, fill="#141414")
    for index, model in enumerate(models):
        for side, angle in enumerate((-.4, pi - .4)):
            x = (2 * index + side) * 250
            render = render_view(model, angle, 221).convert("RGB")
            image.paste(render, (x + 14, center + 24))
            draw.text((x + 14, center), ("Generated" if not index else "Reference")
                      + (" front" if not side else " back"), font=font, fill="#141414")
    return f"{row['case']}_{row['seed']}", image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=STAGE / "caption_review")
    args = parser.parse_args()
    rows = [row for row in read(STAGE / "eos_candidates.json")["candidates"] if not row["exact_reference"]]
    registry = Registry()
    refs = {}
    for row in rows:
        family = row["family"]
        if family not in refs:
            _, graph = next(graphs([registry.rows[family]], registry.arrays))
            _, poses = realize_graph(graph)
            refs[family] = bricknet.graph_to_ldr(replace(graph, transforms=poses)) if poses is not None else None
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for key, image in pool.map(row_image, [(row, refs[row["family"]]) for row in rows]):
            image.save(args.out / (key + ".jpg"), quality=89)
    print(f"{len(rows)} caption review cards", flush=True)


if __name__ == "__main__":
    main()

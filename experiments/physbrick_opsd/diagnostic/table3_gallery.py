"""Validate the Table 3 receipts and make a contact sheet and browsable result gallery."""

import argparse
from html import escape
import json
import math
from pathlib import Path
from statistics import mean, median
import textwrap

from PIL import Image, ImageDraw, ImageFont


PAPER = {"pooled_collision_rate": 0.239, "vqascore": 0.615, "pe": 0.283, "siglip2": 0.639}
METRICS = {"vqascore": "VQAScore", "pe": "PE", "siglip2": "SigLIP 2"}
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def read_json(path):
    return json.loads(path.read_text())


def read_rows(directory):
    return {record["id"]: record for path in directory.glob("*.json") for record in [read_json(path)]}


def read_metrics(out, rendered, cases):
    result = {}
    for metric in METRICS:
        path = out / f"{metric}.jsonl"
        records = {}
        result[metric] = records
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            case_id = row["prompt_key"].removeprefix("sample_")
            scores = row["scores"]
            if (case_id not in rendered or case_id in records or len(scores) != 8
                    or row["caption"] != cases[case_id]["caption"].strip() or not all(map(math.isfinite, scores))
                    or row["max_score"] != max(scores) or abs(row["mean_score"] - mean(scores)) > 1e-10):
                raise ValueError(f"Bad {metric} receipt on official row {case_id}")
            records[case_id] = row
    return result


def summarize(protocol, native, checker, rendered, metrics):
    accepted = [r for r in native.values() if r["status"] == "accepted"]
    checked = [r for r in checker.values() if r.get("collisions") is not None]
    generated_parts = sum(r["parts"] for r in checked)
    invalid_placements = sum(len(r["collisions"]) for r in checked)
    prefixes = [r["first_collision"] if r["first_collision"] is not None else r["parts"] for r in checked]
    return {
        "official_prompts": protocol["official_prompts"],
        "eligible_prompts": protocol["eligible_prompts"],
        "prompts_attempted": len(native),
        "prompts_accepted": len(accepted),
        "first_draw_accepted": sum(r["accepted"]["try"] == 1 for r in accepted),
        "parse_retries_exhausted": len(native) - len(accepted),
        "total_generation_draws": sum(len(r["draws"]) for r in native.values()),
        "accepted_token_cap": sum(r["accepted"]["stop_reason"] == "token_cap" for r in accepted),
        "checker_scored": len(checked),
        "missing_checker_meshes": sum("missing_mesh" in r for r in checker.values()),
        "generated_parts_scored": generated_parts,
        "invalid_placements": invalid_placements,
        "pooled_collision_rate": invalid_placements / generated_parts if generated_parts else None,
        "mean_per_build_collision_rate": mean(len(r["collisions"]) / r["parts"] for r in checked) if checked else None,
        "collision_free_builds": sum(not r["collisions"] for r in checked),
        "median_collision_free_prefix": median(prefixes) if prefixes else None,
        "median_generated_parts": median(r["accepted"]["parsed_parts"] for r in accepted) if accepted else None,
        "median_reference_parts": median(r["reference_parts"] for r in protocol["cases"]),
        "rendered_prompts": len(rendered),
        "metric_prompt_count": {name: len(rows) for name, rows in metrics.items()},
        **{name: mean(r["max_score"] for r in rows.values()) if rows else None for name, rows in metrics.items()},
        "paper_table3_4b": PAPER,
    }


def float_text(value):
    return f"{value:.3f}" if value is not None else "Pending"


def contact_sheet(out, cases, rendered, checker):
    ids = list(rendered)
    n = min(len(ids), 8)
    if not n:
        return
    selected = [ids[round(i * (len(ids) - 1) / max(n - 1, 1))] for i in range(n)]
    width, height = 1400, 80 + math.ceil(n / 4) * 355
    canvas = Image.new("RGB", (width, height), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 27)
    label = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 15)
    body = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 16)
    draw.text((24, 18), "BrickNet 4B  |  Held-out generations", fill="#152b3b", font=title)
    draw.text((26, 52), f"Official validation rows spaced across the {len(ids)} available generations", fill="#455a67", font=body)
    for index, case_id in enumerate(selected):
        x, y = 24 + index % 4 * 340, 84 + index // 4 * 355
        draw.rounded_rectangle((x, y, x + 329, y + 337), 10, fill="#ffffff", outline="#d4dee4")
        for i, view in enumerate((1, 5)):
            with Image.open(out / rendered[case_id]["views"][view]) as image:
                thumb = image.convert("RGB").resize((156, 156), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x + 7 + i * 159, y + 7))
        row = checker[case_id]
        caption = " ".join(cases[case_id]["caption"].split())
        lines = textwrap.wrap(caption, width=34)
        if len(lines) > 6:
            lines = lines[:6]
            lines[-1] = textwrap.shorten(f"{lines[-1]} …", width=34, placeholder="…")
        invalid = len(row["collisions"]) if row.get("collisions") is not None else "?"
        draw.text((x + 10, y + 175), f"VAL {case_id}  ·  {row['parts']} parts  ·  {invalid} colliding", fill="#152b3b", font=label)
        for line, words in enumerate(lines):
            draw.text((x + 10, y + 204 + line * 20), words, fill="#314856", font=body)
    canvas.save(out / "generated_examples.png")


def gallery(out, cases, rendered, checker, metrics, summary):
    cards = []
    for case_id, state in rendered.items():
        row = checker[case_id]
        view_paths = state["views"]
        thumbnails = []
        for index, rel in enumerate(view_paths):
            scores = " · ".join(f"{label} {rows[case_id]['scores'][index]:.3f}"
                                for key, label in METRICS.items() if case_id in (rows := metrics[key]))
            thumbnails.append(
                f'<figure><a href="{rel}"><img src="{rel}" loading="lazy" alt="View {index + 1}"></a>'
                f'<figcaption>View {index + 1}{(" · " + scores) if scores else ""}</figcaption></figure>'
            )
        stats = " · ".join(f"{label} {metrics[key][case_id]['max_score']:.3f}"
                           for key, label in METRICS.items() if case_id in metrics[key])
        invalid = len(row["collisions"]) if row.get("collisions") is not None else "Unavailable"
        case = cases[case_id]
        cards.append(
            f'<article id="val-{case_id}" data-search="{escape(case_id + " " + case["caption"], quote=True)}">'
            f'<h2>Validation row {case_id}</h2><p>{escape(case["caption"])}</p>'
            f'<p class="small">{row["parts"]} generated parts · {invalid} colliding placements · '
            f'{case["reference_parts"]} reference parts · {row["draws"]} draws</p>'
            f'<div class="views">{"".join(thumbnails)}</div>'
            f'<p class="small">{("Best views · " + stats + " · ") if stats else ""}'
            f'<a href="cad/sample_{case_id}.ldr">LDraw CAD</a> · <a href="native/{case_id}.json">Raw generation</a></p></article>'
        )
    collision = float_text(summary["pooled_collision_rate"])
    overview = " · ".join([f"Placement collision rate {collision}"] + [
        f"{label} {float_text(summary[name])} ({summary['metric_prompt_count'][name]} captions)"
        for name, label in METRICS.items()
    ])
    markup = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BrickNet 4B held-out generations</title>
<style>
*{{box-sizing:border-box}} body{{background:#f3f5f7;color:#152b3b;font:16px/1.5 system-ui;margin:0}}
main{{width:min(1360px,96%);margin:2rem auto}} h1{{font-size:clamp(1.6rem,4vw,2.6rem);margin:0}}
h2{{font-size:1.2rem;margin:0}} article{{background:white;border:1px solid #d4dee4;border-radius:12px;padding:1rem;margin:1rem 0}}
input{{width:min(100%,28rem);padding:.6rem;background:white;border:1px solid #8296a3;border-radius:.45rem;font:inherit}}
.views{{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:.25rem}} figure{{margin:0;min-width:0}}
img{{display:block;width:100%;height:auto}} figcaption,.small{{font-size:.78rem;color:#40596a}} a{{color:#175779}}
@media(max-width:1000px){{.views{{grid-template-columns:repeat(4,minmax(0,1fr))}}}}
@media(max-width:550px){{.views{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
</style>
<main><h1>BrickNet 4B held-out generations</h1>
<p>{len(rendered)} generated assemblies · Eight views per caption</p><p>{overview}</p>
<label for="filter">Filter by validation row or caption</label><br><input id="filter" type="search">
{"".join(cards)}</main>
<script>
const filter = document.querySelector("#filter");
filter.addEventListener("input", () => {{
    const query = filter.value.trim().toLowerCase();
    document.querySelectorAll("article").forEach(card => {{
        card.hidden = !card.dataset.search.toLowerCase().includes(query);
    }});
}});
</script></html>
"""
    (out / "gallery.html").write_text(markup, encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify-complete", action="store_true")
    args = cli.parse_args()
    out = args.out
    protocol = read_json(out / "protocol.json")
    cases = {case["id"]: case for case in protocol["cases"]}
    native, checker, render_status = (read_rows(out / directory) for directory in ("native", "checker", "rendered"))
    if not set(render_status) <= set(checker) <= set(native) <= set(cases):
        raise ValueError("Stage receipts disagree on enrolled validation rows")
    rendered = {key: render_status[key] for key in cases if key in render_status
                and render_status[key]["status"] == "rendered"}
    for key, row in rendered.items():
        paths = row["views"]
        if len(paths) != 8 or len(set(paths)) != 8:
            raise ValueError(f"Wrong image count for validation row {key}")
        if args.verify_complete:
            for path in paths:
                with Image.open(out / path) as image:
                    if image.format != "PNG" or image.size != (512, 512):
                        raise ValueError(f"Wrong render format or resolution for validation row {key}")
                    image.verify()
    metrics = read_metrics(out, rendered, cases)
    summary = summarize(protocol, native, checker, rendered, metrics)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    gallery(out, cases, rendered, checker, metrics, summary)
    contact_sheet(out, cases, rendered, checker)
    print(json.dumps(summary, indent=2))
    if args.verify_complete and (len(native) != len(cases) or set(native) != set(checker)
                                 or set(native) != set(render_status)
                                 or any(set(rows) != set(rendered) for rows in metrics.values())):
        raise ValueError("Incomplete Table 3 receipts")


if __name__ == "__main__":
    main()

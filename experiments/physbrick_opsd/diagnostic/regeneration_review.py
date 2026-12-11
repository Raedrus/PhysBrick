"""Replay selected regeneration draws and render a matched review gallery."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path
from statistics import median

from experiments.physbrick_opsd.diagnostic.release_gallery import render_cad
from experiments.physbrick_opsd.diagnostic.release_native import write_json
from experiments.physbrick_opsd.diagnostic.release_regenerate import fits_geometry, parses
from experiments.physbrick_opsd.diagnostic.release_replay import replay_task
from experiments.physbrick_opsd.diagnostic.support_release import explicit_road_wheels


def verify_retry(task):
    base, case, draw, budgets = task
    draw_seed = draw["draw_seed"]
    name = f"{case['id']}_s{draw_seed}"
    path = base / "native" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        source = Path(draw["native_path"])
        path.hardlink_to(source)
    replay_task((base, case, draw_seed, budgets, None, None))
    row = json.loads((base / "replays" / f"{name}.json").read_text())
    for name in ("parsed_parts", "geometry_parts"):
        assert row[name] == draw[name], (name, row[name], draw[name])
    return case["id"], draw_seed, row


def wheel_counts(draw):
    raw = json.loads(Path(draw["native_path"]).read_text())
    text = raw["text"].rstrip("\n") + "\n"
    indices = explicit_road_wheels(text)
    return {"raw_explicit_road_wheels": len(indices),
            "retained_explicit_road_wheels": sum(i < draw["geometry_parts"] for i in indices)}


def measures(results):
    return {
        "attempts": len(results), "fully_parseable": sum(parse for _, parse, _, _ in results),
        "complete_geometry": sum(geometry for _, _, geometry, _ in results),
        "strict_release": sum(accepted and row["certified_parts"] > 0 for accepted, _, _, row in results),
        "complete_geometry_and_release": sum(geometry and row["certified_parts"] > 0 for _, _, geometry, row in results),
        "diagnostic_fallback_releases": sum(not accepted and row["certified_parts"] > 0 for accepted, _, _, row in results),
        "review_parsed_parts_median": median(row["parsed_parts"] for _, _, _, row in results),
        "review_geometry_parts_median": median(row["geometry_parts"] for _, _, _, row in results),
        "review_retained_four_explicit_wheels": sum(row["retained_explicit_road_wheels"] == 4 for _, _, _, row in results),
    }


def gallery(out, attempts):
    result = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock BrickNet 4B regeneration</title>
<style>body{font:16px system-ui;background:#f4f6f8;color:#182b40;margin:2rem auto;padding:0 1rem;max-width:1280px}
article{border-top:1px solid #cbd4df;padding:1rem 0}.stages{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}
figure{margin:0;background:white;padding:.65rem}img{width:100%;max-width:235px;display:block;margin:auto}
small{display:block;color:#425771}details{margin-top:.5rem}@media(max-width:850px){.stages{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:470px){.stages{grid-template-columns:1fr}}</style>
<h1>Stock BrickNet 4B regeneration</h1><p>Up to two fresh from-empty draws after the original. For failed geometry retries, the gallery shows the longest surviving prefix and labels it as a fallback.</p>''']
    for trial in attempts:
        case, seed = trial["case"], trial["seed"]
        result.append(f'<article><h2>{escape(case["id"])} · seed {seed}</h2><p>{escape(case["caption"])}</p><div class="stages">')
        modes = (("Original", trial["baseline"]), ("Parse retry", trial["parse_retry"]),
                 ("Geometry retry", trial["geometry_retry"]))
        for label, stage in modes:
            cads = stage["cads"]
            detail = f'{stage["geometry_parts"]} valid of {stage["parsed_parts"]} parsed · draw {stage["retry_index"] + 1}'
            if stage.get("fallback"):
                detail += " · no fully parseable draw" if label == "Parse retry" else " · prefix fallback"
            result.append(f'<figure><strong>{label}</strong><small>{escape(detail)}</small>')
            for kind in ("geometry", "native", "strict"):
                if cads.get(kind):
                    previews = stage["views"][kind]
                    if kind == "geometry":
                        result.append(f'<img loading="lazy" src="{previews}/quarter.png" alt="{label}, valid geometry">')
                    else:
                        result.append(f'<details><summary>{"Raw output" if kind == "native" else "Certified release"}</summary>'
                                      f'<img loading="lazy" src="{previews}/quarter.png" alt="{label}, {kind}">'
                                      f'<img loading="lazy" src="{previews}/end-b.png" alt="{label}, opposite end"></details>')
            if not cads.get("geometry"):
                result.append('<p>No valid CAD</p>')
            result.append('</figure>')
        result.append('<figure><strong>Supplied reference</strong>')
        if trial["reference_view"]:
            ref = trial["reference_view"]
            result.append(f'<img loading="lazy" src="{ref}/quarter.png" alt="Supplied reference">')
        else:
            result.append('<small>Authored control</small>')
        result.append('</figure></div><details><summary>All draws and first rejection</summary><ul>')
        for draw in trial["draws"]:
            rejection = draw.get("first_geometry_reject")
            stop = f'{rejection["geometry"].replace("_", " ")} at placement {rejection["step"]}' if rejection else "geometry completed"
            result.append(f'<li>Draw {draw["retry_index"] + 1} · {draw["parsed_parts"]} parsed · '
                          f'{draw["geometry_parts"]} valid · {escape(stop)}</li>')
        result.append('</ul></details></article>')
    (out / "comparison.html").write_text("\n".join(result) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("protocol", type=Path)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    out = args.protocol.parent
    protocol = json.loads(args.protocol.read_text())
    archived = Path(protocol["baseline"]).parent
    jobs = {}
    planned = []
    for case in protocol["cases"]:
        for seed in case["seeds"]:
            tag = f"{case['id']}_s{seed}"
            trial = json.loads((out / "runs" / f"{tag}.json").read_text())
            chosen = trial["choices"]
            parse_slot = chosen["parse_retry"] if chosen["parse_retry"] is not None else 0
            geometry_slot = chosen["geometry_retry"] if chosen["geometry_retry"] is not None else chosen["geometry_fallback_for_review"]
            for i in {parse_slot, geometry_slot} - {0}:
                draw = trial["draws"][i]
                jobs[case["id"], draw["draw_seed"]] = (out / "checked_retries", case, draw, protocol["budgets"])
            planned.append((case, seed, trial, parse_slot, geometry_slot))
    verified = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case, draw_seed, row in pool.map(verify_retry, jobs.values()):
            verified[case, draw_seed] = row
            print("replayed", case, draw_seed, row["strict"]["status"], flush=True)

    render_jobs = set()
    attempts, data = [], {mode: [] for mode in ("baseline", "parse_retry", "geometry_retry")}
    for case, seed, trial, parse_slot, geometry_slot in planned:
        orig = trial["draws"][0]
        ref = archived / "views" / case["id"] / "reference" if case["reference"] else None
        record = {"case": case, "seed": seed, "reference_view": os.path.relpath(ref, out) if ref else None,
                  "draws": trial["draws"], "choices": trial["choices"]}
        for label, slot in (("baseline", 0), ("parse_retry", parse_slot), ("geometry_retry", geometry_slot)):
            draw = trial["draws"][slot]
            replay = verified[(case["id"], draw["draw_seed"])] if slot else orig
            row = {**draw, **wheel_counts(draw), "cads": replay["cads"], "certified_parts": replay["certified_parts"]}
            selected = trial["choices"].get(label)
            row["fallback"] = label != "baseline" and selected is None
            row["views"] = {}
            for kind, cad in row["cads"].items():
                if cad:
                    cad = Path(cad)
                    view = (out if slot else archived) / "views" / cad.parent.name / kind
                    row["views"][kind] = os.path.relpath(view, out)
                    if slot:
                        render_jobs.add((cad, view))
            record[label] = row
            acceptable = label == "baseline" or selected is not None
            data[label].append((acceptable, parses(row) and acceptable, fits_geometry(row) and acceptable, row))
        attempts.append(record)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for view in pool.map(render_cad, sorted(render_jobs)):
            print("rendered", view, flush=True)
    gallery(out, attempts)
    summary = {mode: measures(values) for mode, values in data.items()}
    parse_draws = [draw for attempt in attempts for draw in attempt["draws"][1:]
                   if attempt["choices"]["parse_retry"] is None or draw["retry_index"] <= attempt["choices"]["parse_retry"]]
    summary["parse_retry"].update(new_draws_needed=len(parse_draws),
                                  additional_model_seconds=sum(draw["model_seconds"] for draw in parse_draws))
    summary["geometry_retry"].update(new_draws_needed=sum(len(a["draws"]) - 1 for a in attempts),
                                     review_fallbacks=sum(a["geometry_retry"]["fallback"] for a in attempts))
    summary["actual_retry_model_seconds"] = sum(draw["model_seconds"] for a in attempts for draw in a["draws"][1:])
    write_json(out / "results.json", {"summary": summary, "attempts": attempts})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

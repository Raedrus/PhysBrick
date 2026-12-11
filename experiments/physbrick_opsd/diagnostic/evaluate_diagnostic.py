"""Verify the delivered outputs and score them with a held-out visual model."""

import argparse
import json
from collections import Counter
from statistics import mean

import bricknet
from PIL import Image, ImageDraw, ImageFont

from e2brick_plus.opsd.evaluation import paired_bootstrap_contrast, render_cohort_views, score_visual_metrics
from e2brick_plus.opsd.physics import load_opsd_profile, replay_opsd

from run_diagnostic import ARMS, COSTS, OUT, save

LABELS = {
    "baseline": "Baseline",
    "controller_fixes": "Controller fixes",
    "design_first": "Design first",
}
OBJECTS = {
    "R1_03713": "Tilting launcher", "R1_01309": "Split-ring clamp",
    "R1_02758": "Articulated tail", "R1_04982": "Bunny minifigure",
    "R2_00641": "Red and black actuator", "R2_01015": "Seated figure",
    "R2_00573": "Road barrier", "R2_01297": "Wheel assembly",
    "P01": "Tan chair", "P02": "Table lamp", "P03": "Bed",
    "P04": "Cantilever bench", "P05": "Layered counter", "P06": "Binoculars",
    "P07": "Side-claw figure", "P08": "Blue–yellow sculpture",
    "P09": "White-shell figure", "P10": "Green kinetic sculpture",
}


def verified_rows(out, protocol):
    profile = load_opsd_profile()
    budget = protocol["budget_per_arm_case_seed"]
    output = []
    for case in protocol["cases"]:
        for seed in case["seeds"]:
            for arm in ARMS:
                path = out / "runs" / arm / f"{case['id']}_s{seed}.json"
                row = json.loads(path.read_text())
                assert (row["case_id"], row["caption"], row["seed"], row["arm"]) == (
                    case["id"], case["caption"], seed, arm,
                )
                totals = Counter()
                branch_receipts = []
                for candidate in row.pop("candidates"):
                    totals.update(candidate["cost"])
                    totals.update(candidate.get("order_cost", {}))
                    branch_receipts.append({k: v for k, v in candidate.items() if k != "trace"})
                assert all(row["cost"].get(key, 0) == totals[key] for key in COSTS)
                assert totals["draws"] <= budget["native_draws"]
                assert totals["checks"] <= budget["mechanics_calls"]
                assert all(totals[key] <= budget["concrete_placements"] for key in ("placements", "geometry_calls"))
                assert row["depth"] <= budget["depth"]
                row["candidates"] = branch_receipts
                if row["delivered"]:
                    if "native_target_parts" in case:
                        assert row["depth"] == case["native_target_parts"]
                    winner = branch_receipts[row["chosen_slot"]]
                    verdict = winner["verification"]
                    assert verdict["strict_pass"] and verdict["sat"] == verdict["pybullet"] == "PASS"
                    rebuilt, receipts = replay_opsd(row["program"], row["frame"], profile=profile, mechanics=True)
                    assert rebuilt is not None and len(receipts) == rebuilt.depth == row["depth"]
                    assert bricknet.graph_to_ldr(rebuilt.graph) == path.with_suffix(".ldr").read_text()
                    row["prefix_replay_sources"] = [r["load"]["input_sha256"] for r in receipts]
                else:
                    assert row["depth"] == 0 and not path.with_suffix(".ldr").exists()
                output.append(row)
    return output


def headline(rows):
    by_arm = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        delivered = sum(r["delivered"] for r in subset)
        by_arm[arm] = {
            "attempts": len(subset),
            "strict_delivered": delivered,
            "at_least_two_pieces": sum(r["depth"] >= 2 for r in subset),
            "mean_delivered_depth_all_attempts": mean(r["depth"] for r in subset),
            "checked_vqa_8v_mean": mean(r["checked_vqa_8v"] for r in subset),
            "checked_vqa_2v_mean": mean(r["checked_vqa_2v"] for r in subset),
            "checked_vqa_8v_given_delivery": (sum(r["checked_vqa_8v"] for r in subset) / delivered
                                             if delivered else None),
            "mean_cost": {key: mean(r["cost"].get(key, 0) for r in subset) for key in COSTS},
            "mean_seconds": mean(r["seconds"] for r in subset),
        }
    return by_arm


def font(size, bold=False):
    root = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    return ImageFont.truetype(root + ("-Bold.ttf" if bold else ".ttf"), size)


def sheet(rows, views, path, title, view_px=132):
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    cases = list(dict.fromkeys(r["case_id"] for r in rows))
    margin, label_width, top = 26, 205, 112
    col_width, row_height = 2 * view_px + 54, view_px + 26
    canvas = Image.new("RGB", (2 * margin + label_width + col_width * len(ARMS),
                              top + row_height * len(cases) + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 19), title, font=font(26, True), fill="#172735")
    draw.text((margin, 55), "Two views per verified endpoint. Each model is framed independently.",
              font=font(15), fill="#445a6c")
    for j, arm in enumerate(ARMS):
        draw.text((margin + label_width + j * col_width, 85),
                  LABELS[arm], font=font(17, True), fill="#294762")
    for i, cid in enumerate(cases):
        y = top + i * row_height
        draw.line((margin, y, canvas.width - margin, y), fill="#dce5ec")
        name = lookup[cid, ARMS[0]].get("title") or OBJECTS.get(cid, cid)
        draw.text((margin, y + 21), name, font=font(15, True), fill="#172735")
        draw.text((margin, y + 45), cid, font=font(13), fill="#445a6c")
        for j, arm in enumerate(ARMS):
            x = margin + label_width + j * col_width
            row = lookup[cid, arm]
            if row["delivered"]:
                for k, image in enumerate(("front.png", "back.png")):
                    with Image.open(views / row["image_key"] / image) as preview:
                        canvas.paste(preview.convert("RGB").resize((view_px, view_px), Image.Resampling.LANCZOS),
                                     (x + 5 + k * (view_px + 4), y + 17))
                part_label = "part" if row["depth"] == 1 else "parts"
                label = f"{row['depth']} {part_label}"
                if "checked_vqa_8v" in row:
                    label += f"  ·  VQA {row['checked_vqa_8v']:.2f}"
                draw.text((x + 7, y + 6), label, font=font(13), fill="#445a6c")
            else:
                draw.text((x + 6, y + 60), "No certified build", font=font(15), fill="#526477")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=type(OUT), default=OUT)
    parser.add_argument("--sheet-view-px", type=int, default=132)
    args = parser.parse_args()
    out = args.out
    protocol = json.loads((out / "protocol.json").read_text())
    rows = verified_rows(out, protocol)
    print(f"Verified {len(rows)} paired run records and delivered CAD", flush=True)
    views = out / "views"
    render_cohort_views(rows, views, width=224, workers=4)
    print("Finished rendering verified builds", flush=True)
    scores = score_visual_metrics(rows, views, {}, out / "visual", metrics=("vqa",))["vqa"]
    for row in rows:
        row["delivery"] = int(row["delivered"])
        selection = scores.get(f"{row['family']}/{row.get('image_key')}")
        row["checked_vqa_8v"] = selection["v8_max"] if selection else 0.0
        row["checked_vqa_2v"] = selection["v2_mean"] if selection else 0.0
    result = {}
    panels = list(dict.fromkeys(r["panel"] for r in rows))
    for name in panels:
        subset = [r for r in rows if r["panel"] == name]
        groups = {arm: {(r["family"], r["seed"]): r for r in subset if r["arm"] == arm} for arm in ARMS}
        result[name] = {
            "arms": headline(subset),
            "paired_contrasts": {
                arm: {metric: paired_bootstrap_contrast(groups[arm], groups["baseline"], metric)
                      for metric in ("checked_vqa_8v", "checked_vqa_2v", "delivery")}
                for arm in ARMS[1:]
            },
        }
    save(out / "summary.json", result)
    save(out / "evaluated_rows.json", rows)
    sheet_views = views
    if args.sheet_view_px > 224:
        sheet_views = out / "large_views"
        render_cohort_views(rows, sheet_views, width=args.sheet_view_px, workers=4)

    for name in panels:
        subset = [r for r in rows if r["panel"] == name]
        seeds = sorted({r["seed"] for r in subset})
        label = "DEV" if name == "dev" else name.capitalize()
        if name == "gallery" or len(seeds) == 1:
            sheet(subset, sheet_views, out / f"{name}_comparison.png", f"{label} captions · matched diagnostic",
                  view_px=args.sheet_view_px)
        else:
            for seed in seeds:
                sheet([r for r in subset if r["seed"] == seed], sheet_views,
                      out / f"{name}_comparison_seed_{seed}.png", f"{label} captions · seed {seed}",
                      view_px=args.sheet_view_px)
    for panel, data in result.items():
        print(panel, json.dumps(data["arms"]), flush=True)


if __name__ == "__main__":
    main()

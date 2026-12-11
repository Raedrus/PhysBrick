"""Pair exact-size diagnostics and show only their certified builds."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean
from textwrap import fill

from PIL import Image, ImageDraw

from e2brick_plus.opsd.evaluation import paired_bootstrap_contrast

from evaluate_diagnostic import LABELS, font
from run_diagnostic import ARMS, COSTS, save


def load_diagnostic(path):
    protocol = json.loads((path / "protocol.json").read_text())
    rows = json.loads((path / "evaluated_rows.json").read_text())
    indexed = {(row["case_id"], row["seed"], row["arm"]): row for row in rows}
    assert len(indexed) == len(rows)
    return protocol, indexed


def comparison_sheet(cases, pairs, arm, roots, sizes, output, *, column_labels=None, title="BrickNet model comparison"):
    view_width, margin, caption_width = 224, 24, 220
    column_width = 2 * view_width + 28
    first_row, row_height = 100, 262
    page = Image.new("RGB", (2 * margin + caption_width + len(sizes) * column_width,
                             first_row + row_height * len(cases) + margin), "white")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 18), f"{title} · {LABELS[arm]}", font=font(26, True), fill="#172735")
    draw.text((margin, 53), "Two views per strictly verified build, framed independently.",
              font=font(15), fill="#445a6c")
    columns = [margin + caption_width + i * column_width for i in range(len(sizes))]
    labels = column_labels or [f"BrickNet {size.upper()}" for size in sizes]
    for column, label in zip(columns, labels, strict=True):
        draw.text((column + 6, 77), label, font=font(17, True), fill="#294762")

    for index, case in enumerate(cases):
        y = first_row + index * row_height
        draw.line((margin, y, page.width - margin, y), fill="#dce5ec")
        draw.text((margin, y + 19), case["title"], font=font(16, True), fill="#172735")
        draw.multiline_text((margin, y + 49), fill(case["caption"], width=27),
                            font=font(14), fill="#445a6c", spacing=4)
        target = case["native_target_parts"]
        draw.text((margin, y + 185), f"Target · {target} pieces", font=font(15, True), fill="#294762")
        for x, root, row in zip(columns, roots, pairs[case["id"]], strict=True):
            if row["delivered"]:
                draw.text((x + 6, y + 8), f"{row['depth']} pieces · VQA {row['checked_vqa_8v']:.2f}",
                          font=font(14), fill="#445a6c")
                for i, name in enumerate(("front.png", "back.png")):
                    with Image.open(root / "views" / row["image_key"] / name) as view:
                        image = view.convert("RGB").resize((view_width, view_width), Image.Resampling.LANCZOS)
                        page.paste(image, (x + 4 + i * (view_width + 8), y + 28))
            else:
                draw.text((x + 6, y + 70), "No certified build", font=font(17, True), fill="#445a6c")
                reached = max((candidate["parts"] for candidate in row["candidates"]), default=0)
                detail = (f"Reached {reached} of {target} pieces" if reached < target
                          else "Reached target size before certification failed")
                draw.text((x + 6, y + 102), detail, font=font(14), fill="#526477")
    page.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", required=True, type=Path)
    parser.add_argument("--middle", type=Path)
    parser.add_argument("--large", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    roots = [root for root in (args.small, args.middle, args.large) if root is not None]
    protocols, row_sets = zip(*(load_diagnostic(root) for root in roots), strict=True)
    reference = protocols[0]
    for protocol in protocols[1:]:
        for key in ("cases", "arms", "decoder_dtype", "budget_per_arm_case_seed", "selection",
                    "certification", "size_policy"):
            assert reference[key] == protocol[key], f"Unmatched protocol field {key}"
    sizes = [protocol["model"]["base_repo"].removeprefix("Qwen/Qwen3-").lower() for protocol in protocols]
    assert all(size in ("0.6b", "4b", "8b") for size in sizes) and len(set(sizes)) == len(sizes)
    cases = reference["cases"]
    assert all(case["seeds"] == [0] for case in cases)
    expected = {(case["id"], 0, arm) for arm in ARMS for case in cases}
    assert all(rows.keys() == expected for rows in row_sets)

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for arm in ARMS:
        pairs = {case["id"]: tuple(rows[case["id"], 0, arm] for rows in row_sets) for case in cases}
        for case in cases:
            for row in pairs[case["id"]]:
                assert row["caption"] == case["caption"]
                if row["delivered"]:
                    assert len(row["prefix_replay_sources"]) == row["depth"] == case["native_target_parts"]
                    verdict = row["candidates"][row["chosen_slot"]]["verification"]
                    assert verdict["strict_pass"] and verdict["sat"] == verdict["pybullet"] == "PASS"
        groups = {size: {(row["family"], row["seed"]): row for row in rows}
                  for size, rows in zip(sizes, zip(*pairs.values()), strict=True)}
        summaries[arm] = {
            "models": {
                size: {
                    "delivered": sum(row["delivered"] for row in group.values()), "attempts": len(group),
                    "certified_pieces": sum(row["depth"] for row in group.values()),
                    "vqa8": mean(row["checked_vqa_8v"] for row in group.values()),
                    "mean_cost": {key: mean(row["cost"][key] for row in group.values()) for key in COSTS},
                    "seconds": mean(row["seconds"] for row in group.values()),
                }
                for size, group in groups.items()
            },
            "per_case": {case["id"]: {
                "target_parts": case["native_target_parts"],
                "models": {size: {key: row[key] for key in ("status", "depth", "checked_vqa_8v", "seconds", "cost")}
                           for size, row in zip(sizes, pairs[case["id"]], strict=True)},
            } for case in cases},
        }
        for smaller, larger in combinations(sizes, 2):
            summaries[arm][f"paired_{larger}_minus_{smaller}"] = {
                metric: paired_bootstrap_contrast(groups[larger], groups[smaller], metric)
                for metric in ("delivery", "checked_vqa_8v")
            }
        comparison_sheet(cases, pairs, arm, roots, sizes, args.out / f"{arm}_comparison.png")
    save(args.out / "comparison.json", summaries)


if __name__ == "__main__":
    main()

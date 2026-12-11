"""Rendering (8-view + 2-view), visual metrics, independent judges, and 3-way contrasts."""
from __future__ import annotations

import csv
import gc
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import bricknet
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, Qwen2VLForConditionalGeneration

from ..backend import realize_graph
from .geometry import DEFAULT_RESOURCES
from .judges import pybullet_stability_judge, sat_collision_judge
from .physics import load_opsd_profile, replay_opsd

SCORER_MODELS = {
    "siglip": ("google/siglip2-giant-opt-patch16-384", "a713301b217d38485fb2204c808367d10bc3cc40"),
    "vqa": ("Qwen/Qwen2-VL-7B-Instruct", "eed13092ef92e448dd6875b2a00151bd3f7db0ac"),
    "dino": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}

TWO_VIEW_ANGLES = (-0.4, math.pi - 0.4)
EIGHT_VIEW_ANGLES = tuple(-0.4 + k * (2.0 * math.pi / 8.0) for k in range(8))


def _checkpoint_dir(metric: str) -> Path:
    repo, revision = SCORER_MODELS[metric]
    path = Path("data/models") / repo.replace("/", "--") / revision
    if not path.exists():
        path = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    return path


def _render_views_task(item: tuple[Path, str, int]) -> None:
    from experiments.connection_transfer.depth_preview import render_view, triangles

    out_dir, cad_text, width = item
    out_dir.mkdir(parents=True, exist_ok=True)
    data = triangles(bricknet.parse_ldr(cad_text))
    for k, angle in enumerate(EIGHT_VIEW_ANGLES):
        p = out_dir / f"v8_{k}.png"
        if not p.exists():
            render_view(data, angle, width).save(p)
    for name, angle in zip(("front", "back"), TWO_VIEW_ANGLES):
        p = out_dir / f"{name}.png"
        if not p.exists():
            render_view(data, angle, width).save(p)


def render_cohort_views(
    records: Sequence[dict[str, Any]],
    views_dir: Path,
    *,
    width: int = 384,
    workers: int = 8,
) -> dict[str, Path]:
    """Render 8 BrickNet views + 2 continuity views for each unique non-empty CAD program."""
    cads: dict[str, str] = {}
    for row in records:
        ldr_path = row.get("ldr_path")
        if ldr_path and Path(ldr_path).is_file():
            code = Path(ldr_path).read_text()
            key = row["image_key"]
            cads[key] = code

    tasks = []
    out_map: dict[str, Path] = {}
    for key, code in cads.items():
        folder = views_dir / key
        out_map[key] = folder
        needed = [folder / f"v8_{k}.png" for k in range(8)] + [folder / "front.png", folder / "back.png"]
        if not all(p.is_file() for p in needed):
            tasks.append((folder, code, width))

    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_render_views_task, tasks))
    return out_map


@torch.inference_mode()
def score_visual_metrics(
    records: Sequence[dict[str, Any]],
    views_dir: Path,
    references: dict[str, str | None],
    out_dir: Path,
    *,
    metrics: Sequence[str] = ("vqa", "siglip", "dino"),
) -> dict[str, dict[str, dict[str, float]]]:
    """Score 8-view (max-pooled) and 2-view (mean-pooled) VQA, SigLIP2, and DINOv2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unique_items = sorted({(r["family"], r["image_key"], r["caption"]) for r in records if r.get("image_key")})
    view_names = [f"v8_{k}.png" for k in range(8)] + ["front.png", "back.png"]

    def load_imgs(img_key: str) -> list[Image.Image]:
        return [Image.open(views_dir / img_key / name).convert("RGB") for name in view_names]

    results: dict[str, dict[str, Any]] = {}
    for metric in metrics:
        cache_file = out_dir / f"{metric}.json"
        if cache_file.is_file():
            results[metric] = json.loads(cache_file.read_text())["scores"]
            continue

        ckpt = _checkpoint_dir(metric)
        loader = AutoImageProcessor if metric == "dino" else AutoProcessor
        processor = loader.from_pretrained(ckpt, local_files_only=True, use_fast=False)
        cls = Qwen2VLForConditionalGeneration if metric == "vqa" else AutoModel
        dtype = torch.float32 if metric == "dino" else torch.bfloat16
        opts = {"device_map": {"": 0}} if metric == "vqa" else {}
        model = cls.from_pretrained(ckpt, local_files_only=True, dtype=dtype, **opts).cuda().eval()

        scores: dict[str, Any] = {}
        if metric == "dino":
            feats: dict[str, torch.Tensor] = {}
            all_keys = sorted({k for _, k, _ in unique_items} | {v for v in references.values() if v})
            for k in all_keys:
                x = processor(images=load_imgs(k), return_tensors="pt").to("cuda")
                emb = torch.nn.functional.normalize(model(**x).last_hidden_state[:, 0].float(), dim=-1).cpu()
                feats[k] = emb
            for fam, img_key, _ in unique_items:
                ref_key = references.get(fam)
                if ref_key is None or ref_key not in feats:
                    scores[f"{fam}/{img_key}"] = None
                else:
                    # Max cosine across reference views per generated view
                    sim = (feats[img_key] @ feats[ref_key][:8].T).max(dim=-1).values.tolist()
                    scores[f"{fam}/{img_key}"] = {
                        "v8_max": float(max(sim[:8])),
                        "v8_mean": float(np.mean(sim[:8])),
                        "v2_mean": float(np.mean(sim[8:])),
                        "all": sim,
                    }
        elif metric == "siglip":
            for fam, img_key, cap in unique_items:
                x = processor(
                    text=[cap],
                    images=load_imgs(img_key),
                    padding="max_length",
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                ).to("cuda")
                logits = model(input_ids=x.input_ids, pixel_values=x.pixel_values.to(dtype)).logits_per_image
                vals = logits.float().sigmoid()[:, 0].tolist()
                scores[f"{fam}/{img_key}"] = {
                    "v8_max": float(max(vals[:8])),
                    "v8_mean": float(np.mean(vals[:8])),
                    "v2_mean": float(np.mean(vals[8:])),
                    "all": vals,
                }
        else:  # vqa
            yes_id, = processor.tokenizer.encode("Yes", add_special_tokens=False)
            for fam, img_key, cap in unique_items:
                question = "Is this LEGO set " + re.sub(r"[.!?]+$", "", " ".join(cap.split())).lower() + "?"
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
                prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                imgs = load_imgs(img_key)
                x = processor(text=[prompt] * len(imgs), images=imgs, padding=True, return_tensors="pt").to("cuda")
                gen = model.generate(
                    **x, max_new_tokens=1, do_sample=False, output_scores=True, return_dict_in_generate=True
                )
                vals = gen.scores[0].float().softmax(dim=-1)[:, yes_id].tolist()
                scores[f"{fam}/{img_key}"] = {
                    "v8_max": float(max(vals[:8])),
                    "v8_mean": float(np.mean(vals[:8])),
                    "v2_mean": float(np.mean(vals[8:])),
                    "all": vals,
                }

        cache_file.write_text(json.dumps({"model": SCORER_MODELS[metric], "scores": scores}, indent=2) + "\n")
        results[metric] = scores
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return results


def evaluate_independent_judges(
    records: Sequence[dict[str, Any]],
    *,
    profile: dict[str, Any] | None = None,
    resources: Path = DEFAULT_RESOURCES,
) -> list[dict[str, Any]]:
    """Run BrickBench PyBullet and Convex-Subhull SAT judges on every non-empty build."""
    profile = load_opsd_profile() if profile is None else profile
    out = []
    for row in records:
        if not row.get("depth"):
            out.append({**row, "pybullet_status": "EMPTY", "sat_status": "EMPTY"})
            continue
        graph = bricknet.parse_ldr(Path(row["ldr_path"]).read_text())
        pb_res = pybullet_stability_judge(graph, profile=profile, resources=resources)
        sat_res = sat_collision_judge(graph, resources=resources)
        out.append({
            **row,
            "pybullet_status": pb_res["status"],
            "pybullet_disp_ldu": pb_res.get("max_disp_ldu"),
            "sat_status": sat_res["status"],
            "sat_max_pen_ldu": sat_res.get("max_penetration_ldu"),
        })
    return out


def paired_bootstrap_contrast(
    left_rows: dict[tuple[str, int], dict[str, Any]],
    right_rows: dict[tuple[str, int], dict[str, Any]],
    metric: str,
    *,
    mode: str = "all_runs",
    n_boot: int = 10000,
    seed: int = 20261209,
) -> dict[str, Any] | None:
    """Family-cluster paired bootstrap contrast in three modes: all_runs, both_non_empty, equal_part_count."""
    paired_keys = sorted(set(left_rows) & set(right_rows))
    if mode == "both_non_empty":
        paired_keys = [k for k in paired_keys if left_rows[k]["depth"] > 0 and right_rows[k]["depth"] > 0]
    elif mode == "equal_part_count":
        paired_keys = [
            k
            for k in paired_keys
            if left_rows[k]["depth"] > 0 and left_rows[k]["depth"] == right_rows[k]["depth"]
        ]
    elif mode != "all_runs":
        raise ValueError(f"Unknown contrast mode: {mode}")

    by_family: dict[str, list[float]] = defaultdict(list)
    for k in paired_keys:
        lv, rv = left_rows[k].get(metric), right_rows[k].get(metric)
        if lv is None or rv is None or not (math.isfinite(lv) and math.isfinite(rv)):
            continue
        by_family[k[0]].append(float(lv) - float(rv))

    if not by_family:
        return None
    fam_deltas = np.array([np.mean(v) for v in by_family.values()], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(fam_deltas), size=(n_boot, len(fam_deltas)))
    boot = fam_deltas[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "mode": mode,
        "metric": metric,
        "delta": float(fam_deltas.mean()),
        "ci95": [float(lo), float(hi)],
        "families": len(fam_deltas),
        "runs": sum(len(v) for v in by_family.values()),
    }


def summarize_blind_audit(grading_sheet_csv: Path, arm_key_json: Path) -> dict[str, Any]:
    """Summarize graded human blind-audit sheet against an arm key (never guesses blank grades)."""
    arm_key = json.loads(arm_key_json.read_text())
    rows = list(csv.DictReader(grading_sheet_csv.open()))
    ungraded = sum(
        not (r.get("features_present", "").strip() or r.get("features_missing_or_indeterminate", "").strip())
        for r in rows
    )
    if ungraded == len(rows):
        return {"status": "PENDING_HUMAN_GRADING", "total_rows": len(rows), "graded_rows": 0}
    per_arm: dict[str, dict[str, int]] = defaultdict(lambda: {"graded": 0, "present": 0, "missing": 0})
    for r in rows:
        arm = arm_key[r["case"]][r["code"]]
        pres = [x for x in r.get("features_present", "").split(";") if x.strip()]
        miss = [x for x in r.get("features_missing_or_indeterminate", "").split(";") if x.strip()]
        if pres or miss:
            per_arm[arm]["graded"] += 1
            per_arm[arm]["present"] += len(pres)
            per_arm[arm]["missing"] += len(miss)
    return {"status": "GRADED", "total_rows": len(rows), "ungraded_rows": ungraded, "per_arm": dict(per_arm)}

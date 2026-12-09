"""Assemble evaluator-only references and two camera views from archived native endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from math import pi
from pathlib import Path

import bricknet
import numpy as np

from attachments import FAMILY_FILE, REG, graphs
from checked_io import save
from depth_preview import render_view, triangles
from e2brick_plus.backend import realize_graph


def read(path):
    return json.loads(path.read_text())


def render(item):
    path, cad = item
    data = triangles(bricknet.parse_ldr(cad))
    for side, angle in (("front", -.4), ("back", pi-.4)):
        render_view(data, angle, 384).save(path / (side+".png"))


def prepare(out, studies, *, catalogue_only=False, memory_arms=None):
    out.mkdir(parents=True, exist_ok=True)
    known = {r["group_id"]:r for r in map(json.loads,FAMILY_FILE.open())}
    archive = np.load(REG/"derived_graphs.npz")
    arrays = {k:archive[k] for k in archive.files}
    all_rows, references, cads = [], {}, {}

    def image_id(code):
        key = sha256(code.encode()).hexdigest()
        cads[key] = code
        return key

    for study in studies:
        confirmation = (study/"confirmation_cohort.json").exists()
        cases = read(study/("confirmation_cohort.json" if confirmation else "dev_cohort.json"))["cases"]
        stages = ("confirmation",) if confirmation else ("adapters_pilot","memory_pilot","field_runs")
        for path in (p for stage in stages for p in sorted((study/stage).glob("*/*/*.json"))):
            stage, arm, seed, _ = path.relative_to(study).parts
            case = next(c for c in cases if c["id"] == path.stem)
            family = case["family"]
            result = read(path)
            assert result["caption"] == case["caption"] and result["seed"] == int(seed)
            assert result["family"] == family
            if family not in references:
                row = known[family]
                assert row["raw_source_id"] == case["source"]
                _, graph = next(graphs([row], arrays))
                receipt, mats = realize_graph(graph)
                references[family] = dict(source=case["source"], reason=receipt.reason, image=None)
                if mats is not None:
                    references[family]["image"] = image_id(bricknet.graph_to_ldr(replace(graph,transforms=mats)))
            replay = result.get("replay",[])
            assert len(replay) == result["depth"]
            nominal = bool(replay) and all(x.get("load",{}).get("status")=="PASS" for x in replay)
            cad = path.with_suffix(".ldr")
            image = image_id(cad.read_text()) if result["depth"] else None
            all_rows.append(dict(study=study.name,stage=stage,arm=arm,seed=int(seed),family=family,
                                 caption=case["caption"],image=image,depth=result["depth"],nominal=nominal,
                                 checks=result["checks"],placements=result["placements"],seconds=result["seconds"],
                                 endpoint=str(path.resolve()),endpoint_sha256=sha256(path.read_bytes()).hexdigest(),
                                 adapter=result.get("adapter")))
        for stage in stages:
            if not (study/stage).exists(): continue
            observed = [r for r in all_rows if r["study"]==study.name and r["stage"]==stage]
            arms = {"adapters_pilot":{"frozen","ordinary_sft","checked_sft"},
                    "memory_pilot":{"native","catalogue","one_step","sequence"},"field_runs":{"mapped","fresh"},
                    "confirmation":{"native","ordinary_sft","catalogue","one_step","sequence"}}[stage]
            if catalogue_only and stage=="memory_pilot":
                arms={"catalogue"}
            if memory_arms and stage=="memory_pilot":
                arms=set(memory_arms)
            assert {(r["arm"],r["family"],r["seed"]) for r in observed} == {
                (a,c["family"],s) for c in cases for a in arms for s in (0,1)}
            assert len(observed)==len(arms)*len(cases)*2
    tasks=[]
    for key, code in cads.items():
        folder = out/"views"/key
        folder.mkdir(parents=True,exist_ok=True)
        if not all((folder/(side+".png")).exists() for side in ("front","back")):
            tasks.append((folder,code))
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(render,tasks))
    save(out/"inputs.json",dict(rows=all_rows,references=references))
    print(len(all_rows),"scheduled endpoints;",len(cads),"distinct CAD files;",len(references),"families",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("studies",nargs="+",type=Path)
    parser.add_argument("--catalogue-only",action="store_true")
    args=parser.parse_args()
    prepare(args.out,args.studies,catalogue_only=args.catalogue_only)

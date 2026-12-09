"""Run registered secondary retrieval, sensitivity, and caption audit outputs."""

from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import random
import shutil

from PIL import Image

from stage31_primary import DECK as PRIMARY_DECK
from stage32_baselines import INFERENCE, NATIVE, NATIVE_DECK
from week3_common import (BASE_REF, BASELINES, COLLISION, EQUILIBRIUM, GEOMETRY, MIXED, NARROW, PASS_STATES,
                          PRIMARY, RETRIEVAL, SEALED, SECONDARY, WIDE, assert_replay_parity, catalogue_arm,
                          collect_block, differences, native_arm, pinned_policies, read, release_models,
                          replay_with_physics_params, run_interleaved_block, save, stage_arguments, start_stage,
                          verify_scored_regime, write_results)


RETRIEVAL_BLOCK = SECONDARY / "retrieval"
ROUTING_BLOCK = SECONDARY / "root_routing"
RETRIEVAL_REGIME = "retrieval_w4"
RETRIEVAL_DECK = tuple(catalogue_arm(RETRIEVAL_REGIME, MIXED, mode=mode, bank=RETRIEVAL / "bank.json")._replace(
    name=name) for name, mode in (("retrieval_one_step", "one_step"), ("retrieval_sequence", "sequence")))
ROUTED_ARM = "route_eq0_coll1"
ROUTING_DECK = (native_arm("native_w1", ROUTED_ARM, 1),)
SETTINGS = ((.5, .5), (1., .5), (1.5, .5), (1., .25), (1., .75))
NOMINAL = (1., .5)


def scored_outputs():
    for width in (WIDE, NARROW):
        for visual, row in verify_scored_regime(PRIMARY / width, [BASE_REF, MIXED],
                                                mechanics_map={BASE_REF: True, MIXED: True}):
            yield f"{width}/{visual['arm']}", visual, row
    for visual, row in verify_scored_regime(INFERENCE / GEOMETRY, [BASE_REF], mechanics_map={BASE_REF: False}):
        yield f"{GEOMETRY}/{BASE_REF}", visual, row


def sensitivity():
    scenarios = [f"strength={strength:g},friction={friction:g}" for strength, friction in SETTINGS]
    aggregate = {}
    serial = []
    for arm, visual, row in scored_outputs():
        counts = aggregate.setdefault(arm, {key: Counter({status: 0 for status in PASS_STATES}) for key in scenarios})
        audits = {}
        for scenario, (strength, friction) in zip(scenarios, SETTINGS):
            verdict = replay_with_physics_params(row["program"], row["rotation"], strength_scale=strength, friction=friction)
            if (strength, friction) == NOMINAL:
                assert_replay_parity(verdict, row["offline_audit"])
            counts[scenario][verdict["status"]] += 1
            audits[scenario] = verdict
        serial.append(dict(arm=arm, family=row["family"], seed=row["seed"],
                           endpoint_sha256=visual["endpoint_sha256"], verdicts=audits))
    assert len(serial) == 940 and all(sum(counts.values()) == 188 for arm in aggregate.values() for counts in arm.values())
    result = dict(nominal_parity=len(serial), aggregate=aggregate, endpoints=serial)
    save(SECONDARY / "physics_sensitivity.json", result)
    return aggregate


def export_views(study, row, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for view in ("front", "back"):
        target = destination / f"{view}.png"
        if row["image"] is None:
            Image.new("RGB", (384, 384), "white").save(target)
        else:
            shutil.copyfile(study / "visual/views" / row["image"] / f"{view}.png", target)


def visual_exports(cohort):
    studies = {"native_w4/base_ref": (NATIVE / "native_w4", BASE_REF),
               f"{GEOMETRY}/{BASE_REF}": (INFERENCE / GEOMETRY, BASE_REF),
               f"{WIDE}/{BASE_REF}": (PRIMARY / WIDE, BASE_REF),
               f"{NARROW}/{MIXED}": (PRIMARY / NARROW, MIXED),
               f"{WIDE}/{MIXED}": (PRIMARY / WIDE, MIXED)}
    rows = {}
    for label, (study, arm) in studies.items():
        selected = [row for row in read(study / "visual/endpoints.json") if row["arm"] == arm]
        rows[label] = {(row["family"], row["seed"]): row for row in selected}
        assert len(rows[label]) == 188
    audit_root = SECONDARY / "blind_audit"
    ladder = sorted(cohort["cases"], key=lambda case: (sha256(
        ("physbrick-week3-blind-audit-v1/" + case["family"]).encode()).hexdigest(), case["family"]))[:20]
    keys = []
    sheet = []
    for i, case in enumerate(ladder, 1):
        family = case["family"]
        rng = random.Random("physbrick-week3-blind-audit-v1/" + family)
        labels = rng.sample(list(studies), len(studies))
        for code, label in zip("ABCDE", labels):
            row = rows[label][family, 0]
            render_folder = f"case_{i:02d}/{code}"
            export_views(studies[label][0], row, audit_root / "renders" / render_folder)
            sheet.append([f"case_{i:02d}", code, case["caption"], f"renders/{render_folder}/front.png",
                          f"renders/{render_folder}/back.png", "", "", ""])
            keys.append(dict(case=f"case_{i:02d}", code=code, family=family, arm=label, seed=0))
    save(SECONDARY / "blind_audit_key.json", keys)
    with (audit_root / "grading_sheet.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "code", "caption", "front", "back", "features_present",
                         "features_missing_or_indeterminate", "notes"])
        writer.writerows(sheet)

    geometry_label, mixed_label = f"{GEOMETRY}/{BASE_REF}", f"{NARROW}/{MIXED}"
    candidates = []
    for key, geometry in rows[geometry_label].items():
        mixed = rows[mixed_label][key]
        if min(geometry["depth"], mixed["depth"]) < 4 or mixed["checked_vqa"] <= geometry["checked_vqa"]:
            continue
        geom_trace = read(Path(geometry["endpoint"]))
        mix_trace = read(Path(mixed["endpoint"]))
        audit = geom_trace["offline_audit"]
        if audit["status"] == "FAIL" and audit["reason"] == "equilibrium_infeasible" and mix_trace["offline_audit"]["status"] == "PASS":
            candidates.append((key, geometry, mixed, geom_trace, mix_trace))
    candidates.sort(key=lambda item: (-(item[2]["checked_vqa"] - item[1]["checked_vqa"]), *item[0]))
    contrasts = SECONDARY / "qualitative_contrasts"
    selected = []
    for i, (key, geometry, mixed, geom_trace, mix_trace) in enumerate(candidates[:4], 1):
        folder = contrasts / f"contrast_{i}"
        for label, row in ((geometry_label, geometry), (mixed_label, mixed)):
            destination = folder / label.split("/")[0]
            export_views(studies[label][0], row, destination)
            shutil.copyfile(Path(row["endpoint"]).with_suffix(".ldr"), destination / "assembly.ldr")
        failure_depth = geom_trace["offline_audit"]["first_failing_depth"]
        receipt = dict(family=key[0], seed=key[1], caption=mixed["caption"],
                       failure_depth=failure_depth, geometry_failure=geom_trace["replay"][failure_depth - 1],
                       mixed_load_receipts=mix_trace["replay"], endpoints=[geometry["endpoint_sha256"], mixed["endpoint_sha256"]])
        save(folder / "receipt.json", receipt)
        selected.append(dict(family=key[0], seed=key[1], directory=folder.name))
    save(contrasts / "selection.json", dict(eligible=len(candidates), selected=selected))
    return dict(blinded_families=len(ladder), blinded_rows=len(sheet), qualifying_contrasts=len(candidates),
                exported_contrasts=len(selected))


def main():
    args = stage_arguments(__doc__, routing=True)
    cohort = start_stage(args, SECONDARY, prerequisites=(PRIMARY / "results.json", BASELINES / "results.json"),
                         options={"include_root_routing": args.include_root_routing})
    policies = pinned_policies()
    for path, deck, routes in ((RETRIEVAL_BLOCK, RETRIEVAL_DECK, {}),
                               (ROUTING_BLOCK, ROUTING_DECK if args.include_root_routing else (),
                                {ROUTED_ARM: (COLLISION, EQUILIBRIUM)})):
        if not deck:
            continue
        models = {}
        try:
            aliases = {arm.name: policies[MIXED] for arm in deck if arm.mode in ("one_step", "sequence")}
            run_interleaved_block(path, SEALED, "bricknet_sft", deck, policies | aliases, models, root_routes=routes)
        finally:
            release_models(models)
    retrieval, summaries = collect_block(RETRIEVAL_BLOCK, RETRIEVAL_DECK)
    primary, _ = collect_block(PRIMARY, PRIMARY_DECK, evaluate_visuals=False)
    contrasts = {f"{policy}_minus_retrieval_off": differences(group, primary[WIDE][MIXED])
                 for policy, group in retrieval[RETRIEVAL_REGIME].items()}
    assert sum(map(len, retrieval[RETRIEVAL_REGIME].values())) == 376
    if args.include_root_routing:
        routed, routed_summary = collect_block(ROUTING_BLOCK, ROUTING_DECK)
        native, _ = collect_block(NATIVE, NATIVE_DECK, evaluate_visuals=False)
        assert len(routed["native_w1"][ROUTED_ARM]) == 188
        summaries.update(routed_summary)
        for policy in (COLLISION, MIXED):
            contrasts[f"route_eq0_coll1_minus_{policy}"] = differences(routed["native_w1"][ROUTED_ARM], native["native_w1"][policy])
    physics = sensitivity()
    exports = visual_exports(cohort)
    sensitivity_lines = ["## Secondary strength and friction replay",
                         "| Arm | Setting | PASS | FAIL | UNKNOWN | EMPTY |", "|---|---|---:|---:|---:|---:|"]
    for arm, settings in physics.items():
        for setting, counts in settings.items():
            values = " | ".join(str(counts[status]) for status in PASS_STATES)
            sensitivity_lines.append(f"| {arm} | {setting} | {values} |")
    write_results(SECONDARY, "PhysBrick Week 3 · Secondary analyses", summaries, contrasts,
                  observations=["Cross-block timing is descriptive.", "\n".join(sensitivity_lines)],
                  physics_sensitivity=physics, visual_exports=exports,
                  runs=dict(retrieval=376, root_routing=188 if args.include_root_routing else 0))


if __name__ == "__main__":
    main()

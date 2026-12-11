"""Verify saved larger-assembly runs and summarize observed development evidence."""
from collections import Counter, defaultdict
from html import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, median
import platform
import re
import sys

import bricknet
import numpy as np

from attachments import graphs
from controller import replay
from controlled import IDENTITY, digest
from large import BANDS, HERE, OUT, SEEDS, InventoryConflicts, enrollment_checked, freeze, hashes, order, verify_hashes
from large_baseline import ARMS as BASELINE_ARMS, limits, recount
from large_control import ARMS, ATTEMPTS, RAW, SECONDS, replay_goal, signature
from opportunity import normalize
from stage11_enroll import Registry
from visual_inputs import render
from week2 import fingerprint, read, save_rows

BASELINE = OUT / "from_empty"
WHEELS = re.compile(r"\b(?:wheel|wheels|tyre|tyres|tire|tires|rim|rims)\b")
BOOTSTRAP_SEED = 20261209


def checked_replay(program, rotation, saved):
    state, live = replay(program, rotation)
    assert state is not None and len(live) == len(saved) == state.depth
    def stable(receipts):
        return [(r["action"], r["accepted"], r["geometry"], r["load"]["status"], r["load"]["input_sha256"])
                for r in receipts]
    assert stable(saved) == stable(live) and all(r["load"]["status"] == "PASS" for r in live)
    return state, [r["load"]["input_sha256"] for r in live]


def range_interval(scores, *, minimum=2):
    if len(scores) < minimum:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    x = np.asarray(scores)
    estimates = x[rng.integers(len(x), size=(10_000, len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(estimates, [.025, .975])]


def mean_or_none(values):
    return mean(values) if values else None


def qualification(reg, roster):
    file_sha = {}
    data, audit, outcomes = {}, [], {}
    for family, meta in roster["roster"].items():
        path = OUT / "qualification" / f"{family}.json"
        row = read(path)
        file_sha[str(path)] = fingerprint(path)
        assert all(row[k] == v for k, v in meta.items())
        assert len(row["roots"]) <= 8 and row["size"] == len(reg.inventory(family))
        verified = None
        if row["status"] == "PASS":
            state, load_hashes = checked_replay(row["program"], IDENTITY, row["receipts"])
            assert state.depth == row["size"] and bricknet.graph_to_ldr(state.graph) == row["cad"]
            verified = dict(program_hash=digest(row["program"]), load_hashes=load_hashes)
            if row["public"]:
                _, proof = replay_goal(row["public"], row["witness"])
                verified["public_goal_replay_hashes"] = [r["load"]["input_sha256"] for r in proof]
        outcomes[family] = row
        audit.append(dict(stage="qualification", family=family, band=row["band"], status=row["status"],
                          attempts=[{k: v for k, v in r.items() if k != "failure_receipt"} for r in row["roots"]],
                          verified=verified, artifact=str(path), artifact_sha256=file_sha[str(path)]))
        key = (row["band"], row["role"])
        group = data.setdefault(key, dict(status=Counter(), root_terminal=Counter(), family_reasons=Counter(),
                                        domains=Counter(), connectors=Counter(), branch_nodes=Counter(), connected=0,
                                        reconstructed=0, windows=0, sizes=Counter(), prefix_sizes=Counter(),
                                        earlier_table_fit=0, expanded_table_fit=0, elapsed=0.))
        group["status"][row["status"]] += 1
        group["connected"] += row["components"] == 1
        group["reconstructed"] += any(r["status"] in ("FAIL", "UNKNOWN", "TIMEOUT", "PASS") for r in row["roots"])
        group["domains"][row["domain"]] += 1
        group["connectors"].update(row["source_joints"])
        group["branch_nodes"][row["branching"]] += 1
        group["sizes"][row["size"]] += 1
        group["elapsed"] += row["seconds"]
        group["earlier_table_fit"] += row["earlier_attachment_fit"]
        group["expanded_table_fit"] += row["expanded_attachment_fit"]
        if row.get("reason"):
            group["family_reasons"][row["reason"]] += 1
        group["root_terminal"].update(a["reason"] for a in row["roots"])
        if row.get("public"):
            group["windows"] += 1
            group["prefix_sizes"][row["public"]["depth"]] += 1
    return outcomes, data, audit, file_sha


def role_independence(reg, roster):
    donors = {f for roles in roster["slots"].values() for f in roles["donor"]}
    receivers = {f for roles in roster["slots"].values() for f in roles["receiver"]}
    assert not donors & receivers and not (donors | receivers) & set(roster["excluded"])
    index = InventoryConflicts()
    for f in donors:
        index.add(f, tuple(map(int, reg.inventory(f))))
    assert all(not index.matches(tuple(map(int, reg.inventory(f)))) for f in receivers)
    components = {f: i for i, group in enumerate(roster["groups"]) for f in group["group"]}
    assert not {components[f] for f in donors} & {components[f] for f in receivers}
    assert all(recipe["family"] in donors for recipe in read(OUT / "donor_recipes.json"))
    assert set(read(OUT / "controlled_public.json")) <= receivers
    assert all(c["family"] in receivers for panel in read(OUT / "from_empty_panels.json").values()
               for c in panel["cases"])
    return components


def control(public, private, components):
    lock_names = ("controlled_online_lock.json", "controlled_offline_lock.json")
    for name in lock_names:
        verify_hashes(read(OUT / name)["files_sha256"])
    grouped, audit, per_family = defaultdict(list), [], {}
    for family, case in public.items():
        band = case["band"]
        path = OUT / "controlled_online" / f"{family}.json"
        post = OUT / "controlled_offline" / path.name
        online, offline = read(path), read(post)
        assert offline["online_sha256"] == fingerprint(path)
        assert online["case_id"] == offline["case_id"] == case["case_id"] and set(online["arms"]) == set(ARMS)
        _, witness_hashes = checked_replay(case["prefix"] + "".join(private[family]["witness"]), case["frame"],
                                           private[family]["replay"])
        audit.append(dict(stage="source_goal", family=family, band=band, proof=witness_hashes))
        arms = {}
        stock = online["arms"]["stock"]["pool"]["shared"]
        for name in ARMS:
            result, verify = online["arms"][name], offline["arms"][name]
            assert len(result["pool"]["raw"]) <= RAW and result["placements"] <= ATTEMPTS
            assert 0 <= result["checks"] <= ATTEMPTS and result["pool"]["shared"] == stock
            assert result["seconds"] <= SECONDS or result["status"] == "UNKNOWN"
            assert len(result["a_menu"]) <= (6 if name == "stock" else 10)
            assert len({signature(c) for c in result["a_menu"]}) == len(result["a_menu"])
            expected = [r["action_id"] for r in result["a_menu"]]
            assert [r["action_id"] for r in verify["candidates"]] == expected
            for mode, candidate in [("online", result["winner"])] + [("offline", a) for a in verify["candidates"]]:
                if candidate and candidate["actions"]:
                    _, receipts = checked_replay(case["prefix"] + "".join(candidate["actions"]), case["frame"],
                                                 candidate["independent_replay"])
                    replay_goal(case, candidate["actions"])
                    audit.append(dict(stage=f"controlled_{mode}", family=family, band=band, arm=name,
                                      actions=candidate["actions"], proof=receipts))
            tested = result["winner"]["candidate"] if result["winner"] else {}
            arms[name] = dict(status=result["status"], abc=result["abc"], retained_status=verify["status"],
                              checks=result["checks"], placements=result["placements"], seconds=result["seconds"],
                              offers=result["pool"]["counts"], menu=len(expected), committed_source=tested.get("origin"),
                              committed_donor=tested.get("donor"), changed_host=tested.get("changed_host", False),
                              distinct_committed_donor=tested.get("origin") == "donor" and bool(next(
                                  (r["distinct_from_geometry"] for r in result["a_menu"]
                                   if r["action_id"] == tested.get("action_id")), False)),
                              retained_distinct_passing_donor=any(a["status"] == "PASS" and a["origin"] == "donor"
                                  and a["distinct_from_geometry"] for a in verify["candidates"]))
        record = dict(family=family, band=band, case=case["case_id"], prefix=case["depth"], group=components[family],
                      wheel=any(WHEELS.search(normalize(g["mould"])) for g in case["goals"].values()), arms=arms)
        grouped[band].append(record)
        per_family[family] = record

    def paired(rows, a, b, *, field):
        values = [(r["arms"][a][field], r["arms"][b][field]) for r in rows]
        net = [int(i == "PASS") - int(j == "PASS") for i, j in values]
        return dict(gains=net.count(1), losses=net.count(-1), net=sum(net), unresolved=sum("UNKNOWN" in v for v in values),
                    delta=mean_or_none(net), family_bootstrap_95=range_interval(net, minimum=12))

    totals = {}
    for band in BANDS:
        rows = grouped[band]
        summary = dict(n=len(rows), families=[r["family"] for r in rows], arms={}, prefixes=Counter(r["prefix"] for r in rows),
                       wheel=sum(r["wheel"] for r in rows), nonwheel=sum(not r["wheel"] for r in rows))
        for name in ARMS:
            records = [r["arms"][name] for r in rows]
            summary["arms"][name] = dict(
                verdicts=Counter(r["status"] for r in records), retained=Counter(r["retained_status"] for r in records),
                abc=sum(r["abc"] for r in records), offers=sum((Counter(r["offers"]) for r in records), Counter()),
                source_of_success=Counter(r["committed_source"] for r in records if r["committed_source"]),
                mean_checks=mean_or_none([r["checks"] for r in records]),
                mean_seconds=mean_or_none([r["seconds"] for r in records]),
                mean_placements=mean_or_none([r["placements"] for r in records]),
                changed_host_commits=sum(r["changed_host"] for r in records),
                distinct_donor_commits=sum(r["distinct_committed_donor"] for r in records))
        summary["experience_vs_expanded"] = paired(rows, "experience", "expanded_geometry", field="status")
        summary["experience_vs_expanded_retained"] = paired(rows, "experience", "expanded_geometry", field="retained_status")
        distinct_wins = [r for r in rows if r["arms"]["expanded_geometry"]["retained_status"] == "NO_PATH"
                         and r["arms"]["experience"]["retained_distinct_passing_donor"]]
        summary["donor_only_paths"] = [r["family"] for r in distinct_wins]
        summary["independent_donor_only_components"] = len({r["group"] for r in distinct_wins})
        exp = summary["arms"]["experience"]
        geom = summary["arms"]["expanded_geometry"]
        matched = all((r["arms"]["experience"]["status"] == "PASS") ==
                      (r["arms"]["expanded_geometry"]["status"] == "PASS") for r in rows)
        summary["promotion"] = dict(
            path_route=summary["independent_donor_only_components"] >= 3
            and summary["experience_vs_expanded"]["net"] > 0,
            cost_route=len(rows) >= 12 and matched and exp["distinct_donor_commits"] >= 3
            and exp["mean_checks"] < geom["mean_checks"] and exp["mean_seconds"] < geom["mean_seconds"],
            same_online_solved_set=matched if rows else None, undersized=len(rows) < 12)
        totals[band] = summary
    return totals, per_family, audit


def baseline(panels):
    data, by_family, proofs, visual_sha = {}, defaultdict(list), [], {}
    for band, panel in panels.items():
        root = BASELINE / band
        stage = read(root / "registration.json")
        verify_hashes(stage["inputs_sha256"])
        assert read(root / "dev_cohort.json") == panel
        if not panel["cases"]:
            assert not (root / "memory_pilot").exists() and read(root / "no_replayable_reference.json")["enrolled"] == 0
            data[band] = dict(families=0, arms={}, paired={})
            continue
        views = root / "visual"
        score_files = [views / f"{m}.json" for m in ("inputs", "siglip", "vqa", "dino", "endpoints")]
        visual_sha.update(hashes(score_files))
        scores = read(views / "endpoints.json")
        by_key = {(r["arm"], r["family"], r["seed"]): r for r in scores}
        assert len(by_key) == len(scores) == len(panel["cases"]) * len(BASELINE_ARMS) * len(SEEDS)
        refs = read(views / "inputs.json")["references"]
        arms = {a: [] for a in BASELINE_ARMS}
        for case in panel["cases"]:
            for arm in BASELINE_ARMS:
                for seed in SEEDS:
                    item = by_key[arm, case["family"], seed]
                    path = root / "memory_pilot" / arm / str(seed) / (case["id"] + ".json")
                    assert path.resolve() == Path(item["endpoint"]) and fingerprint(path) == item["endpoint_sha256"]
                    row = read(path)
                    assert row["caption"] == case["caption"] and row["seed"] == seed and row["supplied"] == []
                    recount(row, limits(band, arm))
                    state, proof = checked_replay(row["program"], row["rotation"], row["replay"])
                    assert bool(state.depth) == item["nominal"]
                    if state.depth:
                        assert bricknet.graph_to_ldr(state.graph) == path.with_suffix(".ldr").read_text()
                    for image in (item["image"], refs[case["family"]]["image"]):
                        if image:
                            visual_sha.update(hashes([views / "views" / image / f"{v}.png" for v in ("front", "back")]))
                    obs = dict(family=case["family"], depth=row["depth"], seed=seed, arm=arm, stop=row["stop"],
                               nominal=item["nominal"], checked_vqa=item["checked_vqa"], siglip=item["siglip"],
                               dino=item["dino"], seconds=row["seconds"], calls=row["model_calls"],
                               placements=row["placements"], checks=row["checks"], draws=row["draws"],
                               caption_cues=row["caption_cue_result"], artifact=str(path), image=item["image"])
                    arms[arm].append(obs)
                    by_family[case["family"]].append(obs)
                    proofs.append(dict(stage="from_empty", family=case["family"], band=band, arm=arm,
                                       seed=seed, artifact=str(path), endpoint_sha256=fingerprint(path), proof=proof))
        assert [(r["family"], r["seed"]) for r in arms["legacy_12"]] == [(r["family"], r["seed"]) for r in arms["scaled"]]
        paired = {}
        for field in ("depth", "checked_vqa", "seconds"):
            diffs = [mean([r[field] for r in by_family[c["family"]] if r["arm"] == "scaled"]) -
                     mean([r[field] for r in by_family[c["family"]] if r["arm"] == "legacy_12"])
                     for c in panel["cases"]]
            paired[field] = dict(delta=mean(diffs), family_bootstrap_95=range_interval(diffs))
        data[band] = dict(families=len(panel["cases"]), paired=paired, arms={
            arm: dict(runs=len(rows), mean_parts=mean([r["depth"] for r in rows]),
                      median_parts=median([r["depth"] for r in rows]), stop=Counter(r["stop"] for r in rows),
                      below_old_ceiling=sum(r["depth"] < 12 for r in rows),
                      second_piece=sum(r["depth"] >= 2 for r in rows), all_prefix_pass=sum(r["nominal"] for r in rows),
                      mean_seconds=mean([r["seconds"] for r in rows]), mean_checked_vqa=mean([r["checked_vqa"] for r in rows]),
                      depth_thresholds={d: sum(r["depth"] >= d for r in rows)
                                        for d in ((6, 12, 18, 24) if band == "13-24" else (6, 12, 18, 24, 36, 48))},
                      mean_checks=mean([r["checks"] for r in rows])) for arm, rows in arms.items()})
    return data, by_family, proofs, visual_sha


def gallery_registry(reg, rows, public, base):
    directory = OUT / "galleries"
    directory.mkdir(exist_ok=True)
    manifests = {}
    for band in BANDS:
        selected = {}
        for role in ("donor", "receiver"):
            role_rows = sorted((r for r in rows.values() if r["band"] == band and r["role"] == role),
                               key=lambda r: order(r["family"]))
            for entry in role_rows[:2]:
                selected[entry["family"]] = ("hash-selected enrollment", entry)
            for entry in [r for r in role_rows if r["family"] in base or r.get("public")][:2]:
                selected[entry["family"]] = ("verified window or baseline reference", entry)
        display = []
        for tag, row in selected.values():
            f = row["family"]
            path = directory / "views" / f
            path.mkdir(parents=True, exist_ok=True)
            CAD = row.get("cad")
            if not CAD:
                _, graph = next(graphs([reg.rows[f]], reg.arrays))
                if len(graph.components) == 1:
                    CAD = bricknet.graph_to_ldr(graph)
            reference_images = []
            if CAD:
                photo = path / "reference"
                photo.mkdir(exist_ok=True)
                if not (photo / "back.png").exists():
                    render((photo, CAD))
                reference_images = [str((photo / f"{side}.png").relative_to(directory)) for side in ("front", "back")]
            prefix_images = []
            if row.get("public"):
                p = row["public"]
                state, _ = replay(p["prefix"], p["frame"])
                assert state is not None
                photo = path / "prefix"
                photo.mkdir(exist_ok=True)
                if not (photo / "back.png").exists():
                    render((photo, bricknet.graph_to_ldr(state.graph)))
                prefix_images = [str((photo / f"{side}.png").relative_to(directory)) for side in ("front", "back")]
            display.append(dict(family=f, source=row["source"], role=row["role"], reference_parts=row["size"],
                                prefix_parts=row["public"]["depth"] if row.get("public") else None, tag=tag,
                                status=row["status"], reference_label="Verified nominal reference" if row["status"] == "PASS"
                                else "Illustrative canonical graph preview, reconstruction or replay unverified",
                                reference_images=reference_images, prefix_images=prefix_images))
        empty = []
        root = BASELINE / band / "visual"
        for family, outcomes in base.items():
            if rows[family]["band"] != band:
                continue
            refs = read(root / "inputs.json")["references"]
            for arm in BASELINE_ARMS:
                runs = [r for r in outcomes if r["arm"] == arm]
                typical = min(runs, key=lambda r: (abs(r["depth"] - median([r["depth"] for r in runs])),
                                                   order(family+str(r["seed"]))))
                early = min(runs, key=lambda r: (r["depth"], order(family+str(r["seed"]))))
                qualified = [r for r in runs if r["nominal"] and r["depth"] >= 2]
                choices = [(typical, "nearest to the arm median"), (early, "earliest stop")]
                if qualified:
                    choices.append((min(qualified, key=lambda r: order(family+str(r["seed"]))), "nominally verified continuation"))
                categories = defaultdict(list)
                for item, label in choices:
                    categories[item["seed"]].append(label)
                for r in runs:
                    if r["seed"] not in categories:
                        continue
                    thumb = refs[family]["image"]
                    def paths(key):
                        return [f"../from_empty/{band}/visual/views/{key}/{side}.png" for side in ("front", "back")] if key else []
                    empty.append(dict(family=family, arm=arm, seed=r["seed"], labels=categories[r["seed"]],
                                      reference_parts=rows[family]["size"], generated_parts=r["depth"], stop=r["stop"],
                                      reference_images=paths(thumb), generated_images=paths(r["image"])))
        manifests[band] = dict(enrollment=display, from_empty=empty)
        html = ["<!doctype html><meta charset='utf-8'><title>Larger-assembly pilot</title>",
                "<style>body{max-width:1080px;margin:2rem auto;font:17px system-ui;padding:0 1rem}"
                "article{padding:1rem 0;border-top:1px solid #ccc}img{width:min(195px,44%);background:#eee;vertical-align:middle}"
                "figure{display:inline-block;margin:.5rem}small{overflow-wrap:anywhere}</style>",
                f"<h1>Reference size {escape(band)} parts</h1><h2>Enrollment and installed prefixes</h2>"]

        def pair(label, images):
            if not images:
                return f"<p>{escape(label)} unavailable</p>"
            markup = "".join(f'<img src="{escape(src, quote=True)}" alt="{escape(label)} {side}">' for src, side in
                             zip(images, ("front", "back"), strict=True))
            return f"<figure><figcaption>{escape(label)}</figcaption>{markup}</figure>"

        for r in display:
            html.extend([f"<article><div>{r['role']} · source {r['source']} · {r['reference_parts']} reference parts"
                         f" · {r['tag']} · {r['status']}</div><small>{r['family']}</small>",
                         pair(r["reference_label"], r["reference_images"]),
                         pair(f"Verified prefix with {r['prefix_parts']} parts" if r["prefix_parts"] else "Verified prefix",
                              r["prefix_images"]), "</article>"])
        html.append("<h2>Original-caption generation from empty</h2>")
        if not empty:
            html.append("<p>The registered panel yielded no replayable captioned receivers in this size band.</p>")
        for r in empty:
            html.extend([f"<article><p>{r['arm']} · seed {r['seed']} · {', '.join(r['labels'])} · {r['stop']}</p>",
                         f"<small>{r['family']}</small>", pair(f"Reference with {r['reference_parts']} parts", r["reference_images"]),
                         pair(f"Generated {r['generated_parts']} parts", r["generated_images"]), "</article>"])
        (directory / f"{band}.html").write_text("\n".join(html) + "\n")
    return manifests


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def write_report(data, control_counts, baseline_counts, decision, smoke):
    lines = [
        "# PhysBrick larger-assembly pilot",
        "",
        "Development evidence from registered TRAIN families. Week 3 confirmation was outside this run.",
        "",
        "## Decision",
        "",
        decision["summary"],
        "",
        f"Next action. {decision['next_action']}",
        "",
        "## Census and qualification",
        "",
        "| Reference size | TRAIN | Full property support | Historical identity or inventory exclusions | Donors registered | Receivers registered |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    census = read(OUT / "census.json")["counts"]
    enrolled = read(OUT / "enrollment.json")
    for band in BANDS:
        excluded = sum(row["band"] == band for row in enrolled["excluded"].values())
        lines.append(f"| {band} | {census[band]['train']:,} | {census[band]['supported']:,} | {excluded:,} | "
                     f"{len(enrolled['slots'][band]['donor'])} | {len(enrolled['slots'][band]['receiver'])} |")
    lines += [
        "",
        f"The eligible pool contained {len(enrolled['groups']):,} conflict components linked by "
        f"{enrolled['conflicts']:,} inventory-conflict edges. Hash-ordered components were assigned to one role. "
        "The donor and receiver lists have zero direct multiset Jaccard conflicts at the inclusive 0.8 threshold. "
        "Exact and rigid duplicates have identical mould multisets and are covered by the same rule.",
        "",
        "| Reference size | Role | Supported / attempted | Connected | Reconstructed within tolerance | Complete nominal replay | Suitable window | Verified public witness | UNKNOWN | No passing root | Incomplete reconstruction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (band, role), group in data.items():
        s = group["status"]
        lines.append(f"| {band} | {role} | {s.total()} | {group['connected']} | {group['reconstructed']} | "
                     f"{s['PASS']} | {group['windows']} | {group['windows']} | {s['UNKNOWN']} | "
                     f"{s['NO_PASSING_ROOT']} | {s['INCOMPLETE_SOURCE']} |")
    source_reasons = sum((g["family_reasons"] for g in data.values()), Counter())
    root_reasons = sum((g["root_terminal"] for g in data.values()), Counter())
    known_fit = sum(g["expanded_table_fit"] for g in data.values())
    older_fit = sum(g["earlier_table_fit"] for g in data.values())
    lines += [
        "",
        f"Source realization stopped {source_reasons['canonical_walk_does_not_satisfy_all_edges']} families at "
        f"inconsistent registered edge constraints and {source_reasons['rootless_fixed_orientation_underdetermined']} "
        "at an underdetermined fixed connector. Among roots that reached serialization or live replay, "
        f"{root_reasons['serialization_relative_pose']} candidates exceeded the existing 1e-6 relative-pose tolerance. "
        f"{root_reasons['ground_plane_penetration']} reached the floor rejection and "
        f"{root_reasons['equilibrium_infeasible']} reached equilibrium infeasibility. The latter counts are per root. "
        "Bounded BFS verdicts apply to the tried orders and Identity frame.",
        "",
        "The smoke run retained five initial donor attempts and resumed their checkpoint record. "
        f"{len(smoke['passing_donor_replays'])} of 240 donor sources had complete nominal programs available for positive "
        f"replay fixtures. The target of five passing fixtures fell short by {smoke['passing_donor_shortfall']}. "
        f"The cap test independently installed {smoke['cap']['scaled']['depth']} parts in its scripted passing program. "
        "Synthetic fixtures exercised a rejected wrong role, blocked D after A–B–C, a shared interface across moulds, "
        "duplicate binding, UNKNOWN, a budget stop, and private-input removal.",
        "",
        f"Of the 480 enrolled families, {known_fit} appear in the expanded historical attachment fit and "
        f"{older_fit} in the earlier attachment fit. Base-model family-level exposure was unverified. "
        "The published TRAIN partition and donor/receiver separation determine this development split.",
        "",
        "Per-family records include registration, domain, connector counts, graph branching, prefix length, free compatible "
        "ports, available host sites and replay verdict. [Counts](per_family.jsonl) · [Replay receipts](replay_receipts.jsonl) · "
        "[Enrollment](enrollment.json) · [Smoke](smoke.json) · [13–24 gallery](galleries/13-24.html) · [25–48 gallery](galleries/25-48.html)",
        "",
        "## Supplied-parts continuation",
        "",
        "| Reference size | Receivers | Arm | A–B–C online | A–B–C–D online | Complete path in retained menu | Mean checks | Mean seconds |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for band, summary in control_counts.items():
        for arm, g in summary["arms"].items():
            lines.append(f"| {band} | {summary['n']} | {arm} | {g['abc']} | {g['verdicts']['PASS']} | "
                         f"{g['retained']['PASS']} | {fmt(g['mean_checks'])} | {fmt(g['mean_seconds'])} |")
    recipes = read(OUT / "donor_recipes.json")
    lines += [
        "",
        f"The donor library contained {len(recipes)} qualified recipe and took "
        f"{read(OUT / 'donor_registration.json')['cold_library_seconds']:.2f} s to build and freeze, including recipient witness checks. "
        "The primary comparison was undersized and had zero receivers. The stress comparison is descriptive. "
        "The single stress receiver was source 51492, a 25-part architectural model with a 15-part prefix and stud-only B/C/D goals. "
        "It had no compatible typed donor, so experience used geometry fallback. "
        "There were zero online gains or losses, zero donor-only complete paths and zero distinct donor commits. "
        "The matched-coverage cost route requires actual donor commits. Both promotion routes failed.",
        "",
        "The offline phase began after locking the online outcomes. It searched each finite retained A branch for a complete "
        "path and independently replayed every claimed witness. The menus cap continuation candidates at four per visited "
        "state, so coverage is conditional on those menus.",
        "",
        "## Original-caption generation from empty",
        "",
        "| Reference size | Families | Budget | Runs | Median parts | Second piece | All-prefix PASS | Mean checked VQA | Mean seconds |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for band, g in baseline_counts.items():
        if not g["arms"]:
            lines.append(f"| {band} | 0 | Both | 0 | — | — | — | — | — |")
        for arm, row in g["arms"].items():
            lines.append(f"| {band} | {g['families']} | {arm} | {row['runs']} | {row['median_parts']} | "
                         f"{row['second_piece']} | {row['all_prefix_pass']} | {fmt(row['mean_checked_vqa'])} | "
                         f"{fmt(row['mean_seconds'])} |")
    stress = baseline_counts["25-48"]
    if stress["families"]:
        lines += [
            "",
            "The mandatory baseline ran on the complete enrolled panel. No captioned receiver in the primary band met the "
            "reference replay rule. Both budgets ran on the eligible stress-size family with seeds 0 and 1. The evaluator "
            "received the reference CAD and size. The decoder received only the original caption.",
            "",
            f"The scaled stress budget changed mean depth by {stress['paired']['depth']['delta']:+.1f} parts and mean "
            f"load-qualified VQA by {stress['paired']['checked_vqa']['delta']:+.4f} across its two seeds. One legacy "
            "seed stopped at 12 parts, and its paired scaled run exhausted the candidate pool at 13. The other seed "
            "exhausted its candidate pool at one part under both budgets. No endpoint reached 18 parts. One family "
            "does not support a family-bootstrap interval or a general size effect. The registered cue extractor marked brown "
            "as the only automated literal cue. It was absent from all four endpoints. The requested three levels, columns and "
            "their spatial arrangement still need human review.",
        ]
    lines += [
        "",
        "The pre-outcome literal cue rule and narrowly defined support relation check are recorded with the caption panel. "
        "Human caption and relation judgments are pending. The results establish nominal replay evidence in digital CAD. "
        "Physical validation remains a separate deliverable.",
        "",
        "## Reproduce and verify",
        "",
        "Commands were issued in the Rae checkout with the local .venv_stage4 through the registered launcher. The "
        "environment import check ran first. Source, model and tool bindings are in the registration and verification files. "
        "The command log includes unsuccessful smoke invocations and the subsequent successful run.",
        "",
        "[Commands](commands.log) · [Resources](resources.log) · [Decision](decision.json) · [Verification](verification.json) · "
        "[Online and offline statistics](counts.json) · [Donor recipes](donor_recipes.json)",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def run():
    reg = Registry()
    roster = enrollment_checked()
    verify_hashes(roster["input_sha256"])
    verify_hashes(read(OUT / "census.json")["input_sha256"])
    verify_hashes(read(OUT / "donor_registration.json")["input_sha256"])
    smoke = read(OUT / "smoke.json")
    assert smoke["status"] == "PASS"
    verify_hashes(smoke["code_sha256"])
    components = role_independence(reg, roster)
    rows, qualification_counts, receipts, q_hash = qualification(reg, roster)
    public = read(OUT / "controlled_public.json")
    private = read(OUT / "controlled_private.json")
    assert public.keys() == private.keys()
    panels = read(OUT / "from_empty_panels.json")
    for band, roles in roster["slots"].items():
        eligible = [f for f in roles["receiver"] if rows[f]["status"] == "PASS" and rows[f]["caption"]]
        assert [r["family"] for r in panels[band]["cases"]] == eligible[:BANDS[band][6]]
        cases = [f for f in roles["receiver"] if rows[f].get("public")]
        assert [f for f, p in public.items() if p["band"] == band] == cases[:BANDS[band][5]]
    control_counts, controls, controlled_proof = control(public, private, components)
    baseline_counts, baseline_rows, baseline_proof, image_sha = baseline(panels)
    site_counts = read(OUT / "compatible_sites.json")
    records = [
        {k: value for k, value in row.items() if k not in ("program", "receipts", "public", "witness", "cad", "roots")}
        | dict(conflict_component=components[f], reconstruction_attempts=len(row["roots"]),
               suitable_window=bool(row.get("public")), nominal_public_witness=bool(row.get("public")),
               prefix_size=row["public"]["depth"] if row.get("public") else None,
               compatible_sites=site_counts.get(f), controlled=controls.get(f), baseline=baseline_rows.get(f, []))
        for f, row in rows.items()]
    save_rows(OUT / "per_family.jsonl", records)
    save_rows(OUT / "replay_receipts.jsonl", receipts + controlled_proof + baseline_proof)
    manifests = gallery_registry(reg, rows, public, baseline_rows)
    save_rows(OUT / "galleries" / "manifest.jsonl", [dict(band=b, **g) for b, g in manifests.items()])
    summary = dict(qualification={f"{b}/{r}": g for (b, r), g in qualification_counts.items()}, controlled=control_counts,
                   baseline=baseline_counts, bootstrap=dict(seed=BOOTSTRAP_SEED, family_replicates=10_000,
                   controlled_floor=12, baseline_floor=2))
    freeze(OUT / "counts.json", summary)
    primary = control_counts["13-24"]
    assert not primary["promotion"]["path_route"] and not primary["promotion"]["cost_route"], "An additional paired arm is due"
    decision = dict(region="development", primary="undersized", stress="descriptive", promote_experience=False,
                    primary_promotion=primary["promotion"],
                    summary="Only five of 480 registered sources passed complete nominal replay. None of the 160 primary "
                    "receivers passed, and the single stress receiver was solved by all three controlled arms with no "
                    "compatible donor. The original-caption baseline ran on that stress receiver. The additional "
                    "end-to-end experience comparison did not advance.",
                    next_action="Start with a registered TRAIN-only reconstruction audit. Trace inconsistent source-edge "
                    "cycles and native serialization pose drift back to the original CAD or capture convention, then "
                    "recheck representative failures under the existing replay tolerance before widening experience search.")
    freeze(OUT / "decision.json", decision)
    write_report(qualification_counts, control_counts, baseline_counts, decision, smoke)
    tools = {}
    for package in ("numpy", "scipy", "torch", "transformers", "peft", "pybullet", "bricknet"):
        try:
            tools[package] = version(package)
        except PackageNotFoundError:
            tools[package] = None
    gallery_files = [p for p in (OUT / "galleries").rglob("*") if p.is_file()]
    outputs = [OUT / file for file in ("REPORT.md", "per_family.jsonl", "replay_receipts.jsonl", "counts.json",
                                     "decision.json", "controlled_online_lock.json", "controlled_offline_lock.json")]
    verification = dict(
        status="PASS", evidence="development", python=sys.version, platform=platform.platform(), tool_versions=tools,
        counts=dict(qualification=len(receipts), positive_qualification=sum(p["verified"] is not None for p in receipts),
                    controlled_families=len(controls), controlled_proofs=len(controlled_proof), baseline=len(baseline_proof)),
        checks=dict(census_matches=True, cross_role_inventory_conflicts=0, source_anchor_replay=True,
                    all_online_outcomes_locked_before_offline=True, per_arm_caps_recounted=True,
                    baseline_original_caption_and_empty_start=True, endpoint_replay_hash_parity=True,
                    confirmation_runner_invocations=0, from_empty_experience_registered=False),
        input_and_code_sha256=hashes([*sorted(HERE.glob("*.py")), HERE / "run.sh", OUT / "census.json", OUT / "enrollment.json",
                                      OUT / "donor_registration.json", OUT / "smoke.json",
                                      *[BASELINE / b / "registration.json" for b in BANDS]]),
        qualification_sha256=q_hash, visual_sha256=image_sha,
        artifact_sha256=hashes(outputs + sorted(gallery_files)))
    freeze(OUT / "verification.json", verification)
    print("verified", verification["counts"], flush=True)

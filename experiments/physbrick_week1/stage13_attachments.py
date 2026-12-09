"""Fit the expanded TRAIN table without opening the sealed confirmation schedule."""
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from attachments import exclusions, graphs, pose_command
from checked_io import save
from joint_coverage import JointMenus, signature
from prepare_stage15 import InventoryIndex
from stage11_enroll import BASE, ORIGINAL, OUT, Registry, read, rigid_exclusions

DEST = OUT / "stage13_attachments"
HOLDOUT = ORIGINAL / "attachment_split.json"
OLD_TABLE = ORIGINAL / "attachment_table.json"
OLD_PROFILES = BASE / "briconstrain_followup_20261207/joint_profiles.json"
TABLE = DEST / "expanded_attachment_table.json"
PROFILES = DEST / "expanded_joint_profiles.json"
JOINTS = ("stud", "hinge", "axle", "ball", "fixed")


def filtered_train(registry):
    protected, _ = exclusions()
    members = read(OUT / "cohort/train_exclusion_inputs.json")
    cohorts = set(members["family_ids"])
    assert len(cohorts) == 144 and not cohorts & protected
    assert all(inventory == registry.inventory(g).tolist()
               for g, inventory in zip(members["family_ids"], members["inventories"], strict=True))
    holdout = read(HOLDOUT)["holdout"]
    holdout_ids = {r["group_id"] for r in holdout}
    assert len(holdout_ids) == 96 and not holdout_ids & (cohorts | protected)
    blocked = protected | cohorts | holdout_ids
    near = InventoryIndex(registry.inventory(g) for g in sorted(blocked))
    matches, unresolved = rigid_exclusions(registry, cohorts, protected)
    assert not matches["TRAIN"] and not unresolved["TRAIN"]
    train = {g for g, row in registry.rows.items() if row["development_split"] == "TRAIN"}
    fit_ids = {g for g in train - blocked if not near.near(registry.inventory(g))}
    assert not fit_ids & blocked
    return [registry.rows[g] for g in sorted(fit_ids)], holdout, dict(
        protected=len(protected), cohorts=len(cohorts), holdout=len(holdout_ids),
        registered_train=len(train), excluded_train=len(train - fit_ids),
        rigid_matches_against_cohorts=0, rigid_unresolved_against_cohorts=0)


def edges(graph, cache):
    for edge in graph.edges:
        joint = str(edge["family"])
        # The stored edge and its two part IDs determine the relative command.
        code = tuple(edge[k].tobytes() for k in edge.dtype.names if k not in {"a", "b"})
        key = (graph.part_ids[int(edge["a"])], graph.part_ids[int(edge["b"])], code)
        if key not in cache:
            cache[key] = tuple(pose_command(graph, edge, forward) for forward in (True, False))
        for match in cache[key]:
            yield joint, match


def fit_table(rows, registry):
    observations = defaultdict(Counter)
    missing = Counter()
    cache = {}
    for i, (_, graph) in enumerate(graphs(rows, registry.arrays), 1):
        for joint, match in edges(graph, cache):
            if match is None:
                missing[joint] += 1
            else:
                pair, command = match
                observations[pair][command] += 1
        if i % 5000 == 0:
            print("TRAIN graphs processed", i, "unique contacts", len(cache), flush=True)
    table = {pair: [cmd for cmd, _ in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))]
             for pair, tally in sorted(observations.items())}
    frequency = defaultdict(Counter)
    for commands in table.values():
        for cmd in commands:
            tokens = cmd.split()
            if tokens[0] in {"axle", "ball", "hinge"}:
                frequency[signature(tokens)][" ".join(tokens[5:])] += 1
    profiles = {k: [pose for pose, _ in c.most_common(12)] for k, c in sorted(frequency.items())}
    return table, dict(schema="connector_subtype_v2", profiles=profiles), missing


def coverage(holdout, arrays, old_table, expanded_table, old_profiles, expanded_profiles):
    old_menus, new_menus = JointMenus(old_profiles), JointMenus(expanded_profiles)
    counts = {joint: Counter(all=0, representable=0, old_table=0, expanded_table=0,
                            old_union=0, expanded_union=0, gained_union=0, lost_union=0) for joint in JOINTS}
    cache = {}
    menus = {}
    for _, graph in graphs(holdout, arrays):
        for joint, match in edges(graph, cache):
            row = counts[joint]
            row["all"] += 1
            if match is None:
                continue
            row["representable"] += 1
            pair, command = match
            if pair not in menus:
                endpoints = tuple(map(int, pair.split("/")))
                menus[pair] = (set(old_table.get(pair, ())), set(expanded_table.get(pair, ())),
                               set(old_menus.get(*endpoints)), set(new_menus.get(*endpoints)))
            old, new, old_menu, new_menu = menus[pair]
            old_hit, new_hit = command in old, command in new
            old_union, new_union = old_hit or command in old_menu, new_hit or command in new_menu
            row.update(old_table=int(old_hit), expanded_table=int(new_hit), old_union=int(old_union),
                       expanded_union=int(new_union), gained_union=int(new_union and not old_union),
                       lost_union=int(old_union and not new_union))
    return counts


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    start = monotonic()
    registry = Registry()
    fit_rows, holdout, audit = filtered_train(registry)
    print("Eligible TRAIN graphs", len(fit_rows), flush=True)
    table, profiles, missing = fit_table(fit_rows, registry)
    counts = coverage(holdout, registry.arrays, read(OLD_TABLE), table, read(OLD_PROFILES), profiles)
    DEST.mkdir(parents=True, exist_ok=False)
    save(TABLE, table)
    save(PROFILES, profiles)
    save(DEST / "fit_audit.json", dict(audit, fit_families=[r["group_id"] for r in fit_rows],
                                      unrepresentable_fit_edges=missing, seconds=monotonic() - start))
    save(DEST / "coverage_comparison.json", dict(counts=counts, fit=len(fit_rows), held_out=len(holdout),
                                               scope="Both orientations of every held-out edge"))
    print(dict(fit=len(fit_rows), held_out=len(holdout), by_joint=counts), flush=True)


if __name__ == "__main__":
    main()

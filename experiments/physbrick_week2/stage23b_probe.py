"""Measure proposal validity on fixed, independently replayed Native prefixes."""

from collections import defaultdict
from statistics import mean

import numpy as np

from checked_io import save
from common import N
from controller import Ledger, check_step, replay
from startup import seed_for
from week2 import endpoint_path, fingerprint, load_endpoint, read, save_rows
from procedure_model import steps

K = 8
METRICS = ("eos_rate", "geom_pass", "cond_eq_pass", "joint_pass", "unknown_rate")


def states_from_reference(root, out):
    states = []
    for case in read(root / "dev_cohort.json")["cases"]:
        prefixes = {"": 0}
        for seed in (0, 1):
            row = load_endpoint(endpoint_path(root, "base_ref", case, seed), case, seed)
            actions = list(steps(row["program"]))
            for depth in range(1, min(2, len(actions)) + 1):
                prefixes["".join(actions[:depth])] = depth
        for index, (prefix, depth) in enumerate(sorted(prefixes.items())):
            states.append(dict(id=f"{case['id']}_{index}", family=case["family"], prefix=prefix,
                               depth=depth, caption=case["caption"]))
    file = out / "probe_states.jsonl"
    if file.exists():
        from week2 import jsonl
        assert list(jsonl(file)) == states
    else:
        save_rows(file, states)
    return states


def counts(draws, depth):
    eos = sum(row["eos"] for row in draws)
    geometry = sum(row.get("receipt", {}).get("geometry") == "PASS" for row in draws)
    verdicts = [row.get("receipt", {}).get("load", {}).get("status") for row in draws]
    return dict(eos_rate=[eos, K], geom_pass=[geometry, K if depth == 0 else K - eos],
                cond_eq_pass=[verdicts.count("PASS"), geometry], joint_pass=[verdicts.count("PASS"), K],
                unknown_rate=[verdicts.count("UNKNOWN"), geometry])


def run_probe(states, out, models, policies):
    groups = defaultdict(list)
    for i, row in enumerate(states):
        state, receipts = replay(row["prefix"])
        assert state is not None and state.depth == len(receipts) == row["depth"]
        seed = seed_for("w23b-probe/" + row["family"], row["prefix"])
        order = list(policies)
        offset = i % len(order)
        for arm in order[offset:] + order[:offset]:
            path = out / "probe" / arm / f"{row['id']}.json"
            identity = dict(state=row, seed=seed, adapter=policies[arm][1])
            if path.exists():
                record = read(path)
                assert all(record[k] == v for k, v in identity.items())
            else:
                model, tok = models[arm]
                draws = N.proposals(model, tok, row["caption"], row["prefix"], seed, width=K)
                assert len(draws) == K
                ledger = Ledger(float("inf"))
                direction = np.eye(3) if not state.depth else state.rotation
                for draw in draws:
                    if draw["complete"] and not draw["eos"]:
                        _, draw["receipt"] = check_step(state, draw["text"], direction, ledger)
                record = dict(identity, draws=draws, metrics=counts(draws, state.depth))
                save(path, record)
            assert record["metrics"] == counts(record["draws"], state.depth)
            groups[arm].append(record)
        if (i + 1) % 20 == 0 or i + 1 == len(states):
            print(f"fixed-prefix probe {i+1}/{len(states)} states", flush=True)
    return groups


def family_rates(group, depth):
    values = defaultdict(lambda: defaultdict(list))
    totals = {key: [0, 0] for key in METRICS}
    for row in group:
        if depth is not None and row["state"]["depth"] != depth:
            continue
        for key, (n, d) in row["metrics"].items():
            totals[key][0] += n
            totals[key][1] += d
            if d:
                values[key][row["state"]["family"]].append(n / d)
    data = {key: {f: mean(xs) for f, xs in values[key].items()} for key in METRICS}
    return data, {key: dict(mean=mean(data[key].values()) if data[key] else None,
                           families=len(data[key]), numerator=n, denominator=d)
                  for key, (n, d) in totals.items()}


def summarize_probe(groups, comparisons):
    result = {}
    for label, depth in (("overall", None), ("depth_0", 0), ("depth_1", 1), ("depth_2", 2)):
        rates, arms = {}, {}
        for arm, group in groups.items():
            rates[arm], arms[arm] = family_rates(group, depth)
        diffs = {}
        for left, right in comparisons:
            metrics = {}
            for key in METRICS:
                l, r = rates[left][key], rates[right][key]
                families = sorted(l.keys() & r.keys())
                if families:
                    v = np.array([l[f] - r[f] for f in families])
                    boot = np.random.default_rng(1208).choice(v, size=(10000, len(v)), replace=True).mean(1)
                    metrics[key] = dict(delta=float(v.mean()), interval=np.quantile(boot, [.025, .975]).tolist(),
                                        families=len(v))
            diffs[f"{left} minus {right}"] = metrics
        result[label] = dict(arms=arms, paired=diffs)
    return result


def probe(root, out, models, policies, comparisons):
    states = states_from_reference(root, out)
    report = summarize_probe(run_probe(states, out, models, policies), comparisons)
    report["registration"] = dict(k=K, states=len(states), state_sha256=fingerprint(out / "probe_states.jsonl"),
                                  adapter_sha256={arm: value[1] for arm, value in policies.items()})
    save(out / "probe_results.json", report)
    return report

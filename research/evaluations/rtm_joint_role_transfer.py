"""Compare learned joint policy memory with same-evidence role enumeration."""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from functools import cache, partial
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import fits
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_executed_route_provider import (
    alternate,
    checked,
    opaque_store,
    original,
    payload,
)
from rtm_executed_route_transfer import capture_native, run_action
from rtm_joint_role_training import (
    ALL,
    DEVELOPMENT,
    HELD,
    KNOWN,
    restore,
    source_effects,
    transformed_policies,
)
from rtm_learned_competing_readout import FROZEN, neural_nominal, primary_evidence
from rtm_learned_source_acquisition import observation, prior_gain, seal
from rtm_ordered_stage_transfer import capture, install_ordered, predict, resolve
from rtm_partial_source_transfer import ARCHITECTURES, compatible
from rtm_sparse_policy_transfer import CELLS, TARGETS, effects, restore_training
from rtm_stage_operation_transfer import MODELS, report
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS

START = 104000
CONTROLS = ("uniformEnumerated", "developmentEnumerated", "events", "factorized")


def worlds(start=START, seed="rtm/505/held-roles"):
    blocks = list(product(("knownRole", "heldCycle"), product((0, 1), repeat=2))) * 3
    Random(seed).shuffle(blocks)
    return {start + index * 8 + offset: group for index, group in enumerate(blocks) for offset in range(8)}


def install(db, cases, *, track_roles=False):
    install_ordered(db, cases)
    db.execute("UPDATE entries SET stages = 0")
    if track_roles:
        db.execute("CREATE TABLE active_roles (world INTEGER, kind INTEGER, assignment TEXT, residual INTEGER, PRIMARY KEY (world, kind))")
    for world, (family, _) in cases.items():
        rng = Random(f"rtm/505/physical/{world}")
        role = rng.choice(KNOWN if family == "knownRole" else HELD)
        policies = transformed_policies(original(world)[0], role, rng)
        db.executemany("UPDATE entries SET strict = ? WHERE world = ? AND kind = ? AND cell = ? AND store = ?",
                       [(policies[kind][cell], world, kind, cell, opaque_store(world, "shared"))
                        for kind, cell in product(TARGETS, CELLS)])
        if track_roles:
            for kind in TARGETS:
                reference = source_effects(policies[:2], kind, policies[kind][0])
                expected = (reference[index] for index in role)
                residual = sum((a ^ b) << i for i, (a, b) in enumerate(zip(effects(policies[kind]), expected, strict=True)))
                db.execute("INSERT INTO active_roles VALUES (?, ?, ?, ?)", (world, kind, "".join(map(str, role)), residual))
    db.commit()


@cache
def conditional_table(sources, kind, anchor, role):
    reference = source_effects(sources, kind, anchor)
    expected = tuple(reference[index] for index in role)
    rows = []
    for outcomes in compatible({0: anchor}):
        matches = sum(bit == value for bit, value in zip(effects(outcomes), expected, strict=True))
        weight = .915**matches * .085**(3 - matches)
        rows.append((outcomes, weight))
    return rows


def enumerated_sources(visible, weights):
    anchors = tuple(visible[kind][0] for kind in TARGETS)
    for sources in product(*(compatible(conditions) for conditions in visible[:2])):
        joint = Counter()
        for role, mass in weights.items():
            first, second = [conditional_table(sources, kind, anchor, role) for kind, anchor in zip(TARGETS, anchors, strict=True)]
            for (a, weight_a), (b, weight_b) in product(first, second):
                joint[a, b] += mass * weight_a * weight_b
        yield (*sources[0], *sources[1]), joint


def marginal_joint(joint):
    left, right = Counter(), Counter()
    for (first, second), mass in joint.items():
        left[first] += mass
        right[second] += mass
    return left, right


def connected_tables(visible, sources, target, attached):
    detached = [{table: .125 for table in compatible(visible[kind])} for kind in TARGETS]
    positions = TARGETS.index(target)
    states = Counter()
    for prefix, prior in sources:
        marginal = marginal_joint(prior)
        linked = [{table: mass for table, mass in channel.items() if fits(table, visible[kind])}
                  for kind, channel in zip(TARGETS, marginal, strict=True)]
        for witness_attached in (0, 1):
            left, right = (attached, witness_attached) if positions == 0 else (witness_attached, attached)
            if left and right:
                for (a, b), mass in prior.items():
                    if a in linked[0] and b in linked[1]:
                        states[(*prefix, *a, *b)] += mass
            else:
                first = linked[0] if left else detached[0]
                second = linked[1] if right else detached[1]
                for (a, wa), (b, wb) in product(first.items(), second.items()):
                    states[(*prefix, *a, *b)] += wa * wb
    return states


def plan(db, tools, counts, item):
    row, visible, records = item
    step = f"trace/{row['target']}"
    row["first"] = step
    attached, receipt = run_action(db, tools, counts, row, step, f"role-first-{row['world']}", {})
    uniform = dict.fromkeys(ALL, 1 / len(ALL))
    example_count = DEVELOPMENT // len(KNOWN)
    weights = {role: ((example_count if role in KNOWN else 0) + .5) / (DEVELOPMENT + .5 * len(ALL)) for role in ALL}
    arms = {name: connected_tables(visible, enumerated_sources(visible, prior), row["target"], attached)
            for name, prior in (("uniformEnumerated", uniform), ("developmentEnumerated", weights))}
    gains = prior_gain(list(arms["uniformEnumerated"].items()), row["approvedNative"], row["queries"])
    action = min(gains, key=lambda point: (-round(gains[point], 11), point))
    return {**row, "afterFirst": {"attached": attached, "receipt": receipt, "following": action}}, visible, records, arms


def as_joint(tables, mass):
    return {(tuple(a), tuple(b)): float(mass[i, j]) for i, a in enumerate(tables[0]) for j, b in enumerate(tables[1])}


def learned_joint(models, frozen, known, records):
    anchors = tuple(known[kind][0] for kind in TARGETS)
    priors = {}
    for name, memory in models.items():
        memory.replace_observations(primary_evidence(records))
        tables, mass = memory.joint_tables(anchors)
        priors[name] = as_joint(tables, mass)
        if name == "pairs":
            priors["factorized"] = as_joint(tables, mass.sum(dim=1)[:, None] * mass.sum(dim=0)[None, :])
    nominal = neural_nominal(frozen, records, known)
    priors["frozen"] = {(tuple(first), tuple(second)): a * b for (first, a), (second, b) in product(*nominal)}
    return priors


def finish(db, tools, counts, models, frozen, item):
    row, visible, records, direct = item
    action = row["afterFirst"]["following"]
    kind, cell = divmod(action, 4)
    marker = f"role-follow-{row['world']}"
    result, _ = run_action(db, tools, counts, row, action, marker, {})

    def assess(value):
        known = [observed.copy() for observed in visible]
        known[kind][cell] = value
        all_records = (*records, observation(marker, kind, cell, 1, value))
        forecasts = {name: predict({bits: mass for bits, mass in states.items() if bits[action] == value}, row["queries"])
                     for name, states in direct.items()}
        for name, prior in learned_joint(models, frozen, known, all_records).items():
            conditioned = connected_tables(known, [((None,) * 8, prior)], row["target"], row["afterFirst"]["attached"])
            forecasts[name] = predict(conditioned, row["queries"])
        return forecasts

    estimates = assess(result)
    disturbed = assess(1 - result)
    confirmed, _ = run_action(db, tools, counts, row, action, f"role-confirm-{row['world']}", {})
    assert confirmed == result and assess(confirmed) == estimates
    return {**row, "afterSecond": result, "forecasts": estimates,
            "changedOnCorrection": {name: disturbed[name] != values for name, values in estimates.items()}}


def run(release, weights):
    torch.set_num_threads(1)
    cases = worlds()
    counts = Counter()
    models, metadata = restore(weights)
    with TemporaryDirectory(prefix="rtm-joint-role-") as directory:
        root = Path(directory)
        for name in ("training.json", "pairs.safetensors", "events.safetensors"):
            (root / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        earlier, _ = restore_training(root, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, cases)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                initial = [capture(tools, counts, world) for world in cases]
                for row, *_ in initial:
                    row["first"] = f"trace/{row['target']}"
                initial_commitment = seal([row for row, *_ in initial])
                planned = [plan(db, tools, counts, item) for item in initial]
                plan_commitment = seal([row for row, *_ in planned])
                rows = [finish(db, tools, counts, models, earlier["pairs"], item) for item in planned]
                forecast_commitment = seal(rows)
                for row in rows:
                    world, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, counts, world, *divmod(point, 4), 1, f"held-{world}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = cases[world]
                    row["connection"] = f"target-{links[target-2]}-witness-{links[row['witness']-2]}"
                    row["parser"] = "ipaddress" if alternate(world) else "csv"
                    row["transport"] = TRANSPORTS[(world + target) % 2]
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 3 for row in rows)
    summary = report(rows, candidate="pairs", controls=CONTROLS)
    summary.pop("neural")
    return {"run": 505, "releaseCommit": release, "weights": metadata, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalTransportCalls": counts,
            "initialCommitment": initial_commitment, "planCommitment": plan_commitment, "forecastCommitment": forecast_commitment,
            "summary": summary, "rows": rows}


def audit(artifact):
    assert artifact["run"] == 505
    rows = artifact["rows"]
    labels = {"labels", "connection", "transport", "parser", "semantics"}
    forecasts = {"afterSecond", "forecasts", "changedOnCorrection"}
    for name, later in (("initialCommitment", forecasts | {"afterFirst"}), ("planCommitment", forecasts), ("forecastCommitment", set())):
        assert seal([{key: val for key, val in row.items() if key not in labels | later} for row in rows]) == artifact[name]
    counts = Counter()
    for row in rows:
        world = row["world"]
        target, first = row["target"], row["afterFirst"]
        follow = first["following"]
        assert row["first"] == f"trace/{target}"
        outcome, store = checked(first["receipt"], payload(world, target, 0, 0, f"trace-role-first-{world}"))
        assert outcome == 0 and first["attached"] == int(store == row["sourceStore"])
        assert follow in row["approvedNative"] and not set(row["approvedNative"]).intersection(row["queries"])
        kinds = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        kinds.extend([row["target"], follow // 4, follow // 4, *(point // 4 for point in row["queries"])])
        counts.update(TRANSPORTS[(world + kind) % 2] for kind in kinds)
        assert set(row["forecasts"]) == {"uniformEnumerated", "developmentEnumerated", "pairs", "factorized", "events", "frozen"}
    assert counts == artifact["physicalTransportCalls"] and sum(len(row["labels"]) for row in rows) == artifact["heldRequests"]
    return {"verifiedWorlds": len(rows), "verifiedHeldRequests": artifact["heldRequests"], "physicalTransportCalls": counts}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Joint role transfer validator", structured=True)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--weights", type=Path, default=MODELS)
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(args.release_commit, args.weights)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))

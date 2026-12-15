"""Test transfer across native validators with different effects at ordered stages."""

import argparse
import csv
import ipaddress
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
from rtm_competing_relation_probes import AXES, fits
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_executed_route_provider import (
    alternate,
    execute,
    install,
    opaque_store,
    original,
)
from rtm_executed_route_transfer import (
    calibrate_stages,
    capture_native,
    forecast,
    run_action,
)
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import (
    HistoricalPolicies,
    observation,
    prior_gain,
    seal,
)
from rtm_partial_source_transfer import ARCHITECTURES, compatible, partial_world
from rtm_source_reading_plan import source_candidates
from rtm_sparse_policy_transfer import CELLS, DEVELOPMENT, TARGETS, restore_training
from rtm_stage_operation_transfer import MODELS, report
from rtm_stage_value_transfer import validate_transitions
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS

START = 100000
CALIBRATION = (101000, 101003)
OPERATORS = ((0, 1), (1, 0), (0, 0), (1, 1))
AXIS_PRIOR = {(0, 1): 1 / 6, (0, 2): 1 / 6, (1, 2): 1 / 6, (0, 1, 2): .5}


def held_worlds(start=START, seed="rtm/502/held-cohorts"):
    groups = list(product(("sharedEffect", "mixedEffects"), product((0, 1), repeat=2))) * 3
    Random(seed).shuffle(groups)
    return {start + block * 8 + offset: group for block, group in enumerate(groups) for offset in range(8)}


def install_ordered(db, worlds):
    install(db, {**{number: links for number, (_, links) in worlds.items()}, **dict.fromkeys(CALIBRATION, (1, 1))})
    db.execute("CREATE TABLE stage_operations (world INTEGER PRIMARY KEY, operator_a INTEGER, operator_b INTEGER, operator_joint INTEGER)")
    db.executemany("INSERT INTO stage_operations VALUES (?, 1, 1, 1)", [(number,) for number in CALIBRATION])
    for number, (group, _) in worlds.items():
        rng = Random(f"rtm/502/provider-config/{number}")
        axes = rng.choices(tuple(AXIS_PRIOR), tuple(AXIS_PRIOR.values()))[0]
        if group == "sharedEffect":
            operators = (rng.randrange(len(OPERATORS)),) * 3
        else:
            choices = [assignment for assignment in product(range(len(OPERATORS)), repeat=3)
                       if len({assignment[axis] for axis in axes}) > 1]
            operators = rng.choice(choices)
        db.execute("INSERT INTO stage_operations VALUES (?, ?, ?, ?)", (number, *operators))
        db.execute("UPDATE entries SET stages = ? WHERE world = ? AND store = ? AND kind IN (?, ?)",
                   (sum(1 << axis for axis in axes), number, opaque_store(number, "shared"), *TARGETS))
    db.commit()


def validate_native(arguments, strict):
    malformed = arguments["malformed"]
    if alternate(arguments["world"]):
        network = ("192.0.2.0/24", "192.0.2.19/24")[malformed]
        try:
            ipaddress.IPv4Network(network, strict=bool(strict))
        except ValueError:
            return 1
    else:
        row = ("alpha,beta", 'alpha,"beta')[malformed]
        try:
            next(csv.reader([row], strict=bool(strict)))
        except csv.Error:
            return 1
    return 0


def resolve(database, *, allow_challenge=False, **arguments):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        operators = db.execute("SELECT operator_a, operator_b, operator_joint FROM stage_operations WHERE world = ?",
                               (arguments["world"],)).fetchone()
        challenge = arguments.get("challenge")
        if challenge is not None and not allow_challenge:
            raise ValueError("This native preview does not authorize a stage challenge.")
        return execute(db, arguments, stage_details=True, apply_stage=lambda axis, before: OPERATORS[operators[axis]][before],
                       validate=validate_native, challenge=challenge)


@cache
def transformed(table, layout):
    outcomes, trace = [], []
    for cell, bit in enumerate(table):
        for axis, operator in layout:
            if AXES[axis][cell]:
                before = bit
                bit = OPERATORS[operator][before]
                if cell == 3:
                    trace.append((before, bit))
        outcomes.append(bit)
    return tuple(outcomes), tuple(trace)


@cache
def layouts(axes):
    options = {}
    for operations in product(range(len(OPERATORS)), repeat=len(axes)):
        common = 1 / len(OPERATORS) if len(set(operations)) == 1 else 0.
        independent = len(OPERATORS) ** -len(axes)
        options[tuple(zip(axes, operations, strict=True))] = (common, (common + independent) / 2)
    return options


def posterior(visible, sources, target, attached, reached, transitions, *, with_layout=False):
    detached = [[(table, .125) for table in compatible(visible[kind])] for kind in TARGETS]
    needed = (tuple(reached),) if attached else tuple(AXIS_PRIOR)
    common, ordered = Counter(), Counter()
    for origin, nominal in sources:
        for axes in needed:
            for layout, (same_law, flexible_law) in layouts(axes).items():
                linked = []
                for kind, priors in zip(TARGETS, nominal, strict=True):
                    feasible = []
                    for table, mass in priors:
                        outcomes, trace = transformed(tuple(table), layout)
                        if fits(outcomes, visible[kind]) and (kind != target or trace == transitions):
                            feasible.append((outcomes, mass))
                    linked.append(feasible)
                for witness_attached in (0, 1):
                    links = (attached, witness_attached) if target == TARGETS[0] else (witness_attached, attached)
                    first, second = [linked[i] if uses_link else detached[i] for i, uses_link in enumerate(links)]
                    for (a, mass_a), (b, mass_b) in product(first, second):
                        table = (*origin, *a, *b)
                        state = (table, layout) if with_layout else table
                        mass = AXIS_PRIOR[axes] * mass_a * mass_b
                        if same_law:
                            common[state] += same_law * mass
                        ordered[state] += flexible_law * mass
    return {"shared": common, "ordered": ordered}


def historical(history, visible):
    for left, right in product(*(compatible(known) for known in visible[:2])):
        yield (*left, *right), [history.distribution(kind, left, right, visible[kind][0]) for kind in TARGETS]


def capture(tools, counts, world):
    visible = [{} for _ in range(4)]
    observations, stores = [], set()
    for kind, cell, malformed in sorted(original(world)[1]):
        marker = f"initial-{world}-{kind}-{cell}-{malformed}"
        label, store = capture_native(tools, counts, world, kind, cell, malformed, marker)
        if kind < 2:
            assert store is not None
            stores.add(store)
        if malformed:
            visible[kind][cell] = label
        observations.append(observation(marker, kind, cell, malformed, label))
    assert len(stores) == 1
    index = world // 4 % 2
    target, witness = TARGETS[index], TARGETS[1 - index]
    queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    approved = sorted([*source_candidates(visible), *(4 * witness + cell for cell in next_cells(CELLS, set(visible[witness])))])
    assert approved and not set(approved).intersection(queries)
    row = {"world": world, "target": target, "witness": witness, "queries": queries, "approvedNative": approved,
           "initialRecords": [record.__dict__ for record in observations], "sourceStore": stores.pop(),
           "first": f"steps/{target}"}
    return row, visible, observations


def plan(db, tools, counts, calibration, history, item):
    row, visible, records = item
    step, receipt = run_action(db, tools, counts, row, row["first"], f"ordered-trace-{row['world']}", calibration)
    mapping = calibration[str(int(alternate(row["world"])))]
    trace = tuple(validate_transitions(receipt, mapping))
    filters = (row["target"], *step, trace)
    states = posterior(visible, historical(history, visible), *filters)
    assert states["ordered"]
    following = row["approvedNative"]
    values = prior_gain(list(states["ordered"].items()), following, row["queries"])
    action = min(following, key=lambda point: (-round(values[point], 11), point))
    return {**row, "afterFirst": {"step": step, "receipt": receipt, "following": action}}, visible, records, filters, states


def predict(states, queries):
    return forecast([(table, (), mass) for table, mass in states.items()], queries) if states else [.5] * len(queries)


def finish(db, tools, counts, calibration, models, item):
    row, visible, records, filters, direct = item
    action = row["afterFirst"]["following"]
    kind, cell = divmod(action, 4)
    tag = f"follow-{row['world']}"
    result, _ = run_action(db, tools, counts, row, action, tag, calibration)
    queries = row["queries"]

    def predict_with(value):
        known = [observed.copy() for observed in visible]
        known[kind][cell] = value
        evidence = (*records, observation(tag, kind, cell, 1, value))
        aligned = {name: Counter({table: mass for table, mass in options.items() if table[action] == value})
                   for name, options in direct.items()}
        forecasts = {name: predict(states, queries) for name, states in aligned.items()}
        for name, memory in models.items():
            nominal = neural_nominal(memory, evidence, known)
            conditioned = posterior(known, [((None,) * 8, nominal)], *filters)
            forecasts[name] = predict(conditioned["ordered"], queries)
        return forecasts, bool(aligned["shared"])

    forecasts, supported = predict_with(result)
    wrong, _ = predict_with(1 - result)
    replay, _ = run_action(db, tools, counts, row, action, f"confirm-{row['world']}", calibration)
    assert replay == result and predict_with(replay) == (forecasts, supported)
    changed = {name: wrong[name] != forecasts[name] for name in forecasts}
    return {**row, "afterSecond": result, "forecasts": forecasts, "sharedSupported": supported, "changedOnCorrection": changed}


def run(release):
    torch.set_num_threads(1)
    worlds = held_worlds()
    counts = Counter()
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    with TemporaryDirectory(prefix="rtm-ordered-stages-") as directory:
        root = Path(directory)
        for name in ("training.json", "pairs.safetensors", "events.safetensors"):
            (root / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        models, training = restore_training(root, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install_ordered(db, worlds)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                calibration = calibrate_stages(db, tools, CALIBRATION)
                initial = [capture(tools, counts, world) for world in worlds]
                decision_commitment = seal([row for row, *_ in initial])
                planned = [plan(db, tools, counts, calibration, history, item) for item in initial]
                plan_commitment = seal([row for row, *_ in planned])
                rows = [finish(db, tools, counts, calibration, models, item) for item in planned]
                forecast_commitment = seal(rows)
                for row in rows:
                    world, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, counts, world, *divmod(point, 4), 1, f"held-{world}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = worlds[world]
                    row["connection"] = f"target-{links[target - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = "ipaddress" if alternate(world) else "csv"
                    row["transport"] = TRANSPORTS[(world + target) % 2]
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 3 for row in rows)
    other_profiles = []
    for row in rows:
        included = [index for index, point in enumerate(row["queries"]) if point % 4 != 3]
        assert included
        other_profiles.append({**row, "labels": [row["labels"][i] for i in included], "forecasts": {
            name: [values[i] for i in included] for name, values in row["forecasts"].items()}})
    return {"run": 502, "releaseCommit": release, "weightSha256": training["weightSha256"], "stageCalibration": calibration,
            "calibrationCalls": 4 * len(CALIBRATION), "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "physicalTransportCalls": counts, "decisionCommitment": decision_commitment, "planCommitment": plan_commitment,
            "forecastCommitment": forecast_commitment, "summary": report(rows, candidate="ordered", controls=("shared",)),
            "otherProfiles": {"heldRequests": sum(len(row["labels"]) for row in other_profiles),
                              **report(other_profiles, candidate="ordered", controls=("shared",))}, "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Ordered stage validator", structured=True)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(run(args.release_commit), separators=(",", ":"), sort_keys=True))

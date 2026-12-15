"""Discover whether a physical configuration reading explains a relationship change."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import (
    competing_states,
    conditioned_families,
    joint,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_discovered_learned_memory import PROFILES, policy_source
from rtm_function_worlds import descriptor, native_result
from rtm_gated_discovered_memory import native_variant
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import (
    HistoricalPolicies,
    observation,
    prior_gain,
    seal,
)
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_source_reading_plan import confidence_interval, predict, source_candidates
from rtm_sparse_policy_transfer import (
    CELLS,
    DEVELOPMENT,
    TARGETS,
    restore_training,
    table,
)
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

CHANNELS = {
    "display": "display_bit",
    "queue_trace": "flip_a",
    "batch_trace": "flip_b",
    "join_trace": "(flip_a + flip_b + flip_joint) & 1",
    "route_binding": "linked",
}
CALIBRATION = 240
HELD_START = 10000
GROUPS = ("persistent", *(f"reverse/{axis}" for axis in range(3)), "independent")
HELD_FAMILIES = ("persistent",) * 64 + tuple(name for name in GROUPS[1:] for _ in range(32))
CONTROLS = ("fixed", "display", "native")


def true_family(number):
    return GROUPS[number % len(GROUPS)] if number < HELD_START else HELD_FAMILIES[number - HELD_START]


def case(number):
    return partial_world("measure-483-development" if number < HELD_START else "measure-483-held", number)


def install(db, numbers, *, family_of=true_family):
    db.execute("CREATE TABLE routes (world INTEGER PRIMARY KEY, linked, flip_a, flip_b, flip_joint, display_bit)")
    db.execute("CREATE TABLE policies (world, kind, cell, nominal, detached, PRIMARY KEY (world, kind, cell))")
    for number in numbers:
        group = family_of(number)
        rng = Random(f"rtm/483/runtime-config/{number}")
        policy, _ = case(number)
        if group == "independent":
            switches = [rng.randrange(2) for _ in range(3)]
        elif group == "composed":
            axes = rng.sample(range(3), 2)
            switches = [int(axis in axes) for axis in range(3)]
        elif group == "triple":
            switches = [1, 1, 1]
        else:
            switches = [int(group == f"reverse/{axis}") for axis in range(3)]
        db.execute("INSERT INTO routes VALUES (?, ?, ?, ?, ?, ?)", (number, group != "independent", *switches, rng.randrange(2)))
        for kind in range(4):
            local = table(policy[kind][0], tuple(rng.randrange(2) for _ in range(3)))
            db.executemany("INSERT INTO policies VALUES (?, ?, ?, ?, ?)",
                           [(number, kind, cell, policy[kind][cell], local[cell]) for cell in CELLS])
    db.commit()


def actual(db, world, kind, cell, malformed, marker, *, alternate=False):
    a, b = cell & 1, cell >> 1
    (strict,) = db.execute("""SELECT CASE WHEN p.kind < 2 THEN nominal WHEN linked = 0 THEN detached
                            ELSE (nominal + ? * flip_a + ? * flip_b + ? * flip_joint) & 1 END
                            FROM policies AS p JOIN routes AS r USING(world)
                            WHERE p.world = ? AND p.kind = ? AND cell = ?""", (a, b, a * b, world, kind, cell)).fetchone()
    if alternate:
        return int(native_result(descriptor(kind, a, b, malformed), bool(strict), marker, target=True))
    with closing(policy_source()) as profiles:
        return int(native_variant(profiles, kind, PROFILES[cell], malformed, (strict,) * 4, ((0, 0),) * 4, marker))


def resolve(database, world, kind, profile, malformed, marker, *, alternate=False):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as fixture:
        return actual(fixture, world, kind, PROFILES.index(profile), malformed, marker, alternate=alternate)


def measure(db, world, channel):
    expression = CHANNELS[channel]
    (value,) = db.execute(f"SELECT {expression} FROM routes WHERE world = ?", (world,)).fetchone()
    assert value in (0, 1)
    return value


def observed_families(states):
    values = dict.fromkeys(GROUPS, 0.)
    for _, mass, family in states:
        values[family] += mass
    total = sum(values.values())
    return {name: value / total for name, value in values.items()}


def learn_channel(calibration, channel):
    probabilities = dict.fromkeys(GROUPS, .5)
    for _ in range(12):
        mass = dict.fromkeys(GROUPS, 2.)
        positives = dict.fromkeys(GROUPS, 1.)
        for family_probabilities, readings, _ in calibration:
            value = readings[channel]
            responsibility = {name: prior * (probabilities[name] if value else 1 - probabilities[name])
                              for name, prior in family_probabilities.items()}
            total = sum(responsibility.values())
            for name, weight in responsibility.items():
                mass[name] += weight / total
                positives[name] += value * weight / total
        probabilities = {name: positives[name] / mass[name] for name in GROUPS}
    return probabilities


def conditioned(states, likelihood, reading):
    return [(bits, mass * (likelihood[family] if reading else 1 - likelihood[family]), family) for bits, mass, family in states]


def sensor_value(states, likelihood, points):
    total = sum(mass for _, mass, _ in states)
    positive = conditioned(states, likelihood, 1)
    p = sum(mass for _, mass, _ in positive) / total
    yes = predict(joint(positive), points)
    no = predict(joint(conditioned(states, likelihood, 0)), points)
    return p * (1 - p) * mean((a - b) ** 2 for a, b in zip(yes, no, strict=True))


def witnessed_target(number):
    witness = TARGETS[(number // 2) % 2]
    return witness, next(kind for kind in TARGETS if kind != witness)


def calibration_cases(db, history):
    rows = []
    for number in range(CALIBRATION):
        observed = [{cell: actual(db, number, kind, cell, 1, f"calibration-{number}-{kind}-{cell}") for cell in CELLS}
                    for kind in range(4)]
        support = case(number)[1]
        visible = [{cell: value for cell, value in observed[kind].items() if (kind, cell, 1) in support}
                   for kind in range(4)]
        _, target = witnessed_target(number)
        queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
        instruments = {name: measure(db, number, name) for name in CHANNELS}
        rows.append((observed_families(competing_states(history, observed)), instruments, (competing_states(history, visible), queries)))
    return rows


def initial_reads(tools, counts, number):
    visible = [{} for _ in range(4)]
    records = []
    for kind, cell, malformed in sorted(case(number)[1]):
        marker = f"initial-{number}-{kind}-{cell}-{malformed}"
        value = execute(tools, counts, number, kind, cell, malformed, marker)
        records.append(observation(marker, kind, cell, malformed, value))
        if malformed:
            visible[kind][cell] = value
    return visible, records


def capture(tools, counts, history, models, likelihoods, fixed, number):
    visible, records = initial_reads(tools, counts, number)
    witness, target = witnessed_target(number)
    points = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    states = competing_states(history, visible)
    sensors = {name: sensor_value(states, likelihood, points) for name, likelihood in likelihoods.items()}
    selected = max(CHANNELS, key=lambda name: (round(sensors[name], 10), name))
    legal = sorted((*source_candidates(visible), *(4 * witness + cell for cell in next_cells(CELLS, set(visible[witness])))))
    assert not set(points).intersection(legal)
    values = prior_gain(joint(states), legal, points)
    native = max(legal, key=lambda point: (round(values[point], 9), -point))
    estimates = {name: conditioned_families(neural_nominal(memory, records, visible), visible, (None,) * 8)
                 for name, memory in models.items()}
    return {"world": number, "initial": [obs.__dict__ for obs in records], "points": points, "target": target, "witness": witness,
            "selected": selected, "fixed": fixed, "nativeProbe": native, "approvedNative": legal, "sensorValues": sensors,
            "nativeValues": list(values.items()), "initialPrediction": predict(joint(states), points)}, states, estimates


def readings(db, tools, counts, likelihoods, plan, direct, neural):
    number = plan["world"]
    points = plan["points"]
    forecasts = {}
    observed = {}
    for arm, name in (("adaptive", plan["selected"]), ("fixed", plan["fixed"]), ("display", "display")):
        value = measure(db, number, name)
        observed[arm] = value
        condition = conditioned(direct, likelihoods[name], value)
        forecasts[arm] = predict(joint(condition), points)
        if arm == "adaptive":
            for model, weights in neural.items():
                forecasts[model] = predict(joint(conditioned(weights, likelihoods[name], value)), points)
            saved = observed_families(condition)
            wrong = observed_families(conditioned(direct, likelihoods[name], 1 - value))
            path = Path(db.execute("PRAGMA database_list").fetchone()[2])
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as reread:
                confirmed = measure(reread, number, name)
            restored = conditioned(direct, likelihoods[name], confirmed)
            assert value == confirmed and observed_families(restored) == saved
            assert predict(joint(restored), points) == forecasts[arm]
    point = plan["nativeProbe"]
    observed["native"] = execute(tools, counts, number, *divmod(point, 4), 1, f"native-probe-{number}")
    forecasts["native"] = predict(joint([entry for entry in direct if entry[0][point] == observed["native"]]), points)
    forecasts["before"] = plan["initialPrediction"]
    return {**plan, "observed": observed, "forecasts": forecasts, "sensorPosterior": saved, "changedOnSensorCorrection": saved != wrong}


def controlled_change(db, row):
    number, target = row["world"], row["target"]
    with closing(sqlite3.connect(":memory:")) as copy:
        copy.execute("CREATE TABLE routes (world, linked, flip_a, flip_b, flip_joint, display_bit)")
        copy.execute("CREATE TABLE policies (world, kind, cell, nominal, detached)")
        copy.executemany("INSERT INTO routes VALUES (?, ?, ?, ?, ?, ?)", db.execute("SELECT * FROM routes WHERE world = ?", (number,)))
        copy.executemany("INSERT INTO policies VALUES (?, ?, ?, ?, ?)", db.execute("SELECT * FROM policies WHERE world = ?", (number,)))

        def observe(suffix):
            return measure(copy, number, "queue_trace"), actual(copy, number, target, 1, 1, f"control-{number}-{suffix}")

        baseline = observe("original")
        copy.execute("UPDATE routes SET flip_a = 1 - flip_a WHERE world = ?", (number,))
        changed = observe("changed")
        copy.execute("UPDATE routes SET flip_a = 1 - flip_a WHERE world = ?", (number,))
        restored = observe("restored")
        linked = measure(copy, number, "route_binding")
        assert restored == baseline and changed[0] == 1 - baseline[0] and (baseline[1] != changed[1]) == bool(linked)
        return {"before": baseline, "afterChange": changed, "afterRestore": restored, "linked": linked}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scores = {arm: mean((p - y) ** 2 for p, y in zip(probabilities, row["labels"], strict=True))
                  for arm, probabilities in row["forecasts"].items()}
        target = row["target"]
        for group in ("all", row["group"], f"target/{target}", TRANSPORTS[(row["world"] + target) % 2]):
            groups[group].append(scores)
    report = {group: {name: mean(case[name] for case in cases) for name in cases[0]} for group, cases in groups.items()}
    interval = {name: confidence_interval([case[name] - case["adaptive"] for case in groups["all"]]) for name in CONTROLS}
    scores = report["all"]
    gates = {"sameBudgetGain": all(scores[name] - scores["adaptive"] >= .01 for name in CONTROLS),
             "boundedGroupRegression": all(values["adaptive"] - values[name] <= .005 for group, values in report.items()
                                           if group != "all" for name in CONTROLS),
             "pairedInterval": all(bounds[0] > 0 for bounds in interval.values()),
             "sameEvidenceNeuralGain": scores["adaptive"] - scores["pairs"] >= .01}
    return report, interval, gates


def evaluate(weights, release):
    torch.set_num_threads(1)
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    counts = Counter()
    worlds = range(HELD_START, HELD_START + len(HELD_FAMILIES))
    with TemporaryDirectory() as directory:
        database = Path(directory) / "configuration.sqlite3"
        with closing(sqlite3.connect(database)) as db:
            install(db, [*range(CALIBRATION), *worlds])
            calibration = calibration_cases(db, history)
            likelihoods = {name: learn_channel(calibration, name) for name in CHANNELS}
            fixed = max(CHANNELS, key=lambda name: mean(sensor_value(states, likelihoods[name], points)
                                                        for _, _, (states, points) in calibration))
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE) as http,
                  mcp_tool(__file__, arguments=(str(database),)) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                plans = [capture(tools, counts, history, models, likelihoods, fixed, number) for number in worlds]
                decision = seal([plan for plan, *_ in plans])
                rows = [readings(db, tools, counts, likelihoods, *plan) for plan in plans]
                forecast = seal(rows)
                for row in rows:
                    number = row["world"]
                    row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}")
                                     for point in row["points"]]
                    row["group"] = true_family(number)
                    row["controlledChange"] = controlled_change(db, row)
    scores, intervals, gates = summarize(rows)
    return {"run": 483, "releaseCommit": release, "weightSha256": training["weightSha256"], "worlds": len(rows),
            "calibrationWorlds": CALIBRATION, "calibrationNativeCalls": CALIBRATION * 16,
            "calibrationInstrumentCalls": CALIBRATION * len(CHANNELS), "prospectiveToolCalls": counts,
            "readingsPerArm": len(rows), "measurementRechecks": len(rows), "controlNativeCalls": 3 * len(rows),
            "controlInstrumentCalls": 4 * len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "decisionCommitment": decision, "forecastCommitment": forecast, "channelLikelihoods": likelihoods,
            "selectedChannels": Counter(row["selected"] for row in rows), "fixedChannel": fixed,
            "scores": scores, "pairedIntervals": intervals, "gates": gates, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Measured relationship configuration")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.weights, args.release_commit), separators=(",", ":"), sort_keys=True))

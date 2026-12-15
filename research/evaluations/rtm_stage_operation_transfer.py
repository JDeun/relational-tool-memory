"""Compare competing meanings of the same executed stage on held parser policies."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import AXES, reverse_effects
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_executed_route_provider import alternate, execute, install
from rtm_executed_route_transfer import (
    add_scoped_states,
    best,
    branch,
    calibrate_stages,
    capture,
    capture_native,
    direct_states,
    filter_nominal,
    forecast,
    run_action,
)
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import HistoricalPolicies, observation, seal
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_source_reading_plan import confidence_interval
from rtm_sparse_policy_transfer import DEVELOPMENT, TARGETS, restore_training
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS

START = 98000
CALIBRATION = (98200, 98203)
PRIOR = {"flip": .5, "restrict": .25, "permit": .25}
CONTROLS = ("flip", "flipSameEvidence", "ordinary")
MODELS = Path(__file__).resolve().parents[1] / "models"


def held_worlds(start=START, seed="rtm/497/held-stage-semantics"):
    blocks = list(product(PRIOR, product((0, 1), repeat=2))) * 2
    Random(seed).shuffle(blocks)
    return {start + index * 8 + offset: block for index, block in enumerate(blocks) for offset in range(8)}


def resolve(database, *, stage_details=False, **arguments):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        value, = db.execute("SELECT forced_strict FROM semantics WHERE world = ?", (arguments["world"],)).fetchone()
        return execute(db, arguments, stage_value=value, stage_details=stage_details)


def replace_reached(bits, axes, value):
    return tuple(value if any(AXES[axis][cell] for axis in axes) else bit for cell, bit in enumerate(bits))


TRANSFORM = {"flip": reverse_effects, "restrict": partial(replace_reached, value=1),
             "permit": partial(replace_reached, value=0)}


def pool(families):
    return [(bits, signature, mass * PRIOR[name]) for name, states in families.items()
            for bits, signature, mass in states]


def predictions(states, queries):
    return forecast(states, queries) if states else [.5] * len(queries)


def choose(states, actions, queries, *, two=False):
    return best(states, actions, queries, following=actions if two else ())[0] if states else actions[0]


def prepare(tools, counts, history, number):
    target = (number // 4) % 2
    target_pair = TARGETS[1 - target], TARGETS[target]
    row, legacy, visible, records = capture(tools, counts, history, number, with_stages=True, target_pair=target_pair)
    families = {"flip": legacy, **{name: direct_states(history, visible, retain_axes=True, transform=TRANSFORM[name])
                                   for name in ("restrict", "permit")}}
    mixed = pool(families)
    ordinary = choose(mixed, row["approvedNative"], row["queries"], two=True)
    row["first"] = {"trace": f"steps/{row['target']}", "ordinary": ordinary}
    return row, families, visible, records


def plan(db, tools, counts, calibration, item):
    row, families, visible, records = item
    first, ordinary = row["first"]["trace"], row["first"]["ordinary"]
    step, receipt = run_action(db, tools, counts, row, first, f"first-stage-{row['world']}", calibration)
    outcome, _ = run_action(db, tools, counts, row, ordinary, f"first-ordinary-{row['world']}", calibration)
    traced = {name: branch(states, first, step) for name, states in families.items()}
    native = branch(pool(families), ordinary, outcome)
    choices = row["approvedNative"]
    following = {"mixed": choose(pool(traced), choices, row["queries"]),
                 "flip": choose(traced["flip"], choices, row["queries"]),
                 "ordinary": choose(native, [point for point in choices if point != ordinary], row["queries"])}
    after = {"step": step, "receipt": receipt, "ordinaryOutcome": outcome, "following": following}
    return {**row, "afterFirst": after}, traced, native, visible, records


def learned(models, row, visible, records, action, value, *, nominal_filters=None):
    kind, cell = divmod(action, 4)
    known = [observed.copy() for observed in visible]
    known[kind][cell] = value
    evidence = (*records, observation("follow-up", kind, cell, 1, value))
    first, result = row["first"]["trace"], row["afterFirst"]["step"]
    outputs = {}
    for name, memory in models.items():
        nominal = neural_nominal(memory, evidence, known)
        families = {}
        for family, transform in TRANSFORM.items():
            options = defaultdict(float)
            alternatives = nominal if nominal_filters is None else filter_nominal(nominal, nominal_filters[family])
            add_scoped_states(options, alternatives, known, (None,) * 8, retain_axes=True, transform=transform)
            families[family] = [(bits, signature, mass) for (bits, signature), mass in options.items()]
        conditioned = branch(pool(families), first, result)
        outputs[name] = predictions(conditioned, row["queries"])
    return outputs


def finish(db, tools, counts, calibration, models, item):
    row, traced, native, visible, records = item
    following = row["afterFirst"]["following"]
    observed = {name: run_action(db, tools, counts, row, point, f"second-{name}-{row['world']}", calibration)[0]
                for name, point in following.items()}
    action, value = following["mixed"], observed["mixed"]
    queries = row["queries"]
    mixed = pool(traced)
    direct = predictions(branch(mixed, action, value), queries)
    memories = learned(models, row, visible, records, action, value)
    restored, _ = run_action(db, tools, counts, row, action, f"recheck-{row['world']}", calibration)
    wrong = predictions(branch(mixed, action, 1 - value), queries)
    wrong_memories = learned(models, row, visible, records, action, 1 - value)
    assert restored == value and predictions(branch(mixed, action, restored), queries) == direct
    assert learned(models, row, visible, records, action, restored) == memories
    estimates = {"mixed": direct, "flip": predictions(branch(traced["flip"], following["flip"], observed["flip"]), queries),
                 "flipSameEvidence": predictions(branch(traced["flip"], action, value), queries),
                 "ordinary": predictions(branch(native, following["ordinary"], observed["ordinary"]), queries), **memories}
    same_evidence = {name: sum(mass for _, _, mass in branch(states, action, value)) for name, states in traced.items()}
    probabilities = {name: mass * PRIOR[name] for name, mass in same_evidence.items()}
    total = sum(probabilities.values())
    assert total > 0
    posterior = {name: mass / total for name, mass in probabilities.items()}
    changed = {"mixed": wrong != direct, **{name: wrong_memories[name] != memories[name] for name in memories}}
    return {**row, "afterSecond": observed, "forecasts": estimates, "operatorPosterior": posterior, "changedOnCorrection": changed}


def report(rows, *, candidate="mixed", controls=CONTROLS):
    groups = defaultdict(list)
    for row in rows:
        scores = {arm: mean((p - y)**2 for p, y in zip(forecast, row["labels"], strict=True))
                  for arm, forecast in row["forecasts"].items()}
        for group in ("all", row["semantics"], row["connection"], row["parser"], row["transport"], f"target-{row['target']}"):
            groups[group].append(scores)
    scores = {group: {name: mean(row[name] for row in members) for name in members[0]} for group, members in groups.items()}

    def compare(candidate, controls):
        gains = {name: scores["all"][name] - scores["all"][candidate] for name in controls}
        intervals = {name: confidence_interval([row[name] - row[candidate] for row in groups["all"]]) for name in controls}
        worst = max(values[candidate] - values[name] for group, values in scores.items() if group != "all" for name in controls)
        return {"gains": gains, "intervals": intervals, "worstGroupRegression": worst,
                "accepted": min(gains.values()) >= .01 and worst <= .005 and min(bounds[0] for bounds in intervals.values()) > 0}

    return {"scores": scores, "candidate": compare(candidate, controls), "neural": compare("pairs", (candidate, "events")),
            "correctionsChanged": {name: sum(row["changedOnCorrection"][name] for row in rows)
                                   for name in rows[0]["changedOnCorrection"]}}


def evaluate(release, weights):
    torch.set_num_threads(1)
    worlds = held_worlds()
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    counts = Counter()
    with TemporaryDirectory(prefix="rtm-stage-operation-") as directory:
        root = Path(directory)
        if weights is None:
            weights = root
            for name in ("training.json", "pairs.safetensors", "events.safetensors"):
                (weights / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        models, training = restore_training(weights, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, {**{number: links for number, (_, links) in worlds.items()}, **dict.fromkeys(CALIBRATION, (1, 1))})
            db.execute("CREATE TABLE semantics (world INTEGER PRIMARY KEY, forced_strict INTEGER)")
            forced = {"flip": None, "restrict": 1, "permit": 0}
            policies = {number: forced[name] for number, (name, _) in worlds.items()}
            policies.update(dict.fromkeys(CALIBRATION))
            db.executemany("INSERT INTO semantics VALUES (?, ?)", policies.items())
            db.commit()
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                calibration = calibrate_stages(db, tools, CALIBRATION)
                initial = [prepare(tools, counts, history, number) for number in worlds]
                initial_commitment = seal([item[0] for item in initial])
                planned = [plan(db, tools, counts, calibration, item) for item in initial]
                plan_commitment = seal([item[0] for item in planned])
                rows = [finish(db, tools, counts, calibration, models, item) for item in planned]
                forecast_commitment = seal(rows)
                for row in rows:
                    number, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, counts, number, *divmod(point, 4), 1, f"holdout-{number}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = worlds[number]
                    row["connection"] = f"target-{links[target - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = f"backend-{int(alternate(number))}"
                    row["transport"] = TRANSPORTS[(number + target) % 2]
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 6 for row in rows)
    return {"run": 497, "releaseCommit": release, "weightSha256": training["weightSha256"], "stageCalibration": calibration,
            "calibrationCalls": 4 * len(CALIBRATION), "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "physicalTransportCalls": counts, "initialCommitment": initial_commitment, "planCommitment": plan_commitment,
            "forecastCommitment": forecast_commitment, "summary": report(rows), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Versioned parser stage semantics", structured=True)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        parser.add_argument("--weights", type=Path)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.release_commit, args.weights), separators=(",", ":"), sort_keys=True))

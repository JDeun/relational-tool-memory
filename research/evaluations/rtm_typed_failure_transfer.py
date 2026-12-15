"""Transfer typed failure memories to held native tool policies at matched cost."""

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_source_acquisition import seal
from rtm_source_reading_plan import confidence_interval
from rtm_typed_failure_training import (
    CELLS,
    COPY_PROBABILITY,
    GATES,
    ISOLATED,
    JOINT,
    OUTCOMES,
    TARGETS,
    TypedObservation,
    feature,
    generate,
    policy_outcome,
    restore,
    seed_points,
)
from rtm_workload_probe_transport import TRANSPORTS

from rtm_service.versioned_execution import recover_versioned, request_identity

VERSION = "typed-policy-1"
SCHEMA = sha256(b"rtm/508/typed-failure/v1").hexdigest()
ROUTE = "/v2/validate-sample"
PROFILES = ("기본", "révisé", "測定", "ancho")
START = 108000


class Sample(BaseModel):
    world: int
    tool: Literal[0, 1, 2, 3]
    profile: Literal["기본", "révisé", "測定", "ancho"]
    faults: Literal[0, 1, 2, 3]
    marker: str


API = {"openapi": "3.1.0", "info": {"title": "Read-only typed sample validation", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": Sample.model_json_schema()}}}}}}}


def held_worlds(start=START, seed="rtm/508/held-worlds"):
    families = ["knownConditions", "novelConditions"] * 12
    Random(seed).shuffle(families)
    return {start + block * 8 + offset: family for block, family in enumerate(families) for offset in range(8)}


def install(db, worlds):
    db.execute("CREATE TABLE policies (world INTEGER, tool INTEGER, syntax INTEGER, maximum INTEGER, first INTEGER, PRIMARY KEY (world, tool))")
    for world, family in worlds.items():
        policies = generate(world, novel=family == "novelConditions", split="physical-holdout")
        db.executemany("INSERT INTO policies VALUES (?, ?, ?, ?, ?)", [(world, tool, *policy) for tool, policy in enumerate(policies)])
    db.commit()


def native_syntax(use_json, fault, strict):
    try:
        if use_json:
            json.loads('["a\x01b"]' if fault else '["alpha"]', strict=strict)
        else:
            next(csv.reader(['alpha,"beta' if fault else "alpha,beta"], strict=strict))
    except (json.JSONDecodeError, csv.Error):
        return False
    return True


def native_limit(db, use_json, fault, strict):
    size, maximum = (2 if fault else 1), (1 if strict else 3)
    try:
        if use_json:
            Draft202012Validator({"type": "array", "maxItems": maximum}).validate([1] * size)
        else:
            db.execute("CREATE TEMP TABLE request_sizes (size INTEGER, limit_value INTEGER, CHECK(size <= limit_value))")
            db.execute("INSERT INTO request_sizes VALUES (?, ?)", (size, maximum))
    except (ValidationError, sqlite3.IntegrityError):
        return False
    return True


def native_validators(db, world, profile, faults, policy):
    cell = PROFILES.index(profile)
    syntax, maximum, _ = policy
    use_json = bool(world // 2 % 2)
    return {1: partial(native_syntax, use_json, bool(faults & 1), bool(syntax & (1 << cell))),
            2: partial(native_limit, db, use_json, bool(faults & 2), bool(maximum & (1 << cell)))}


def check_native(db, world, profile, faults, policy):
    first = policy[2]
    validators = native_validators(db, world, profile, faults, policy)
    for stage in (first, 3 - first):
        if not validators[stage]():
            return stage
    return 0


def execute_id(identity):
    return sha256(f"rtm/508/attempt/{VERSION}/{identity}".encode()).hexdigest()


def resolve(database, **arguments):
    world, tool = arguments["world"], arguments["tool"]
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        policy = db.execute("SELECT syntax, maximum, first FROM policies WHERE world=? AND tool=?", (world, tool)).fetchone()
        outcome = check_native(db, world, arguments["profile"], arguments["faults"], policy)
    identity = request_identity(arguments, {})
    receipt = {"scope": f"typed-{world}-{tool}", "request_sha256": identity, "attempt": execute_id(identity),
               "policy_version": VERSION, "status": "completed", "outcome": int(outcome != 0)}
    return {"receipt": receipt, "classification": OUTCOMES[outcome]}


def payload(world, item, marker):
    tool, cell, faults = item
    return {"world": world, "tool": tool, "profile": PROFILES[cell], "faults": faults, "marker": marker}


def checked(result, arguments):
    bound = recover_versioned(execute_id(request_identity(arguments, {})), VERSION, lookup=lambda _: result["receipt"],
                              query={"payload": arguments, "context": {}, "schema_sha256": SCHEMA},
                              evidence_scope=f"typed-{arguments['world']}-{arguments['tool']}")
    outcome = OUTCOMES.index(result["classification"])
    assert bound["status"] == "completed" and bound["outcome"] == int(outcome != 0)
    return outcome


def take(tools, counts, world, item, marker):
    arguments = payload(world, item, marker)
    transport = TRANSPORTS[(world + item[0]) % 2]
    counts[transport] += 1
    result = tools[transport](arguments)
    return checked(result, arguments), result


POLICIES = tuple(product(GATES, GATES, ISOLATED))


def fit_result(policy, observed, *, typed):
    for cell, faults, value in observed:
        predicted = policy_outcome(policy, cell, faults)
        if (predicted != value if typed else bool(predicted) != bool(value)):
            return False
    return True


def category_source(observations, *, typed):
    feasible = [policy for policy in POLICIES if fit_result(policy, observations, typed=typed)]
    assert feasible
    joint = Counter((syntax, limit) for syntax, limit, _ in feasible)
    syntax, limit = Counter(a for a, _, _ in feasible), Counter(b for _, b, _ in feasible)
    return len(feasible), joint, syntax, limit


def direct_posteriors(conditions, target, *, typed):
    sources = [category_source(conditions[tool], typed=typed) for tool in (0, 1)]
    noise = (1 - COPY_PROBABILITY) / len(GATES)
    weights = {}
    for syntax, limit, first in POLICIES:
        policy = (syntax, limit, first)
        if not fit_result(policy, conditions[target], typed=typed):
            continue
        shared, separate = [], []
        for total, joint, old_syntax, old_limit in sources:
            syntax_mass = COPY_PROBABILITY * old_syntax[syntax] / total
            limit_mass = COPY_PROBABILITY * old_limit[limit] / total
            shared.append(COPY_PROBABILITY**2 * joint[syntax, limit] / total + noise * (syntax_mass + limit_mass) + noise**2)
            separate.append((syntax_mass + noise, limit_mass + noise))
        weights[policy] = (sum(shared) + separate[0][0] * separate[1][1] + separate[1][0] * separate[0][1]) / 8
    assert sum(weights.values()) > 0
    return weights


def direct_predictions(states, points):
    weight = sum(states.values())
    outputs = []
    for _, cell, faults in points:
        mass = [0.] * len(OUTCOMES)
        for policy, probability in states.items():
            mass[policy_outcome(policy, cell, faults)] += probability
        outputs.append([value / weight for value in mass])
    return outputs


def expected_loss(states, action, queries):
    _, cell, faults = action
    children = defaultdict(dict)
    for policy, weight in states.items():
        children[policy_outcome(policy, cell, faults)][policy] = weight
    total = sum(states.values())
    return sum(sum(child.values()) / total * mean(sum(p * (1 - p) for p in row) / 2
               for row in direct_predictions(child, queries)) for child in children.values())


def prepare(tools, counts, world, *, take_records=take):
    target = TARGETS[world // 4 % 2]
    seen = seed_points(world, target)
    queries = [(target, cell, JOINT) for cell in CELLS if (target, cell, JOINT) not in seen]
    approved = [(target, cell, mode) for cell, mode in product(CELLS, ISOLATED)]
    rows, conditions, receipts = [], [[], [], [], []], []
    for index, item in enumerate(seen):
        marker = f"seed-{index}"
        outcome, packet = take_records(tools, counts, world, item, marker)
        tool, cell, faults = item
        rows.append(TypedObservation(marker, marker, feature(*item), outcome))
        conditions[tool].append((cell, faults, outcome))
        receipts.append({"point": item, "marker": marker, "response": packet})
    return {"world": world, "target": target, "queries": queries, "approved": approved, "initialRecords": receipts}, conditions, rows


def plan(item):
    row, conditions, observations = item
    states = direct_posteriors(conditions, row["target"], typed=True)
    selected = min(row["approved"], key=lambda point: (round(expected_loss(states, point, row["queries"]), 12), point))
    return {**row, "intervention": selected}, conditions, observations


def assess(tools, counts, models, item):
    row, conditions, observations = item
    world, (tool, cell, faults) = row["world"], row["intervention"]
    outcome, packet = take(tools, counts, world, row["intervention"], "isolate")
    conditions[tool].append((cell, faults, outcome))
    probe = TypedObservation("isolate", "isolate", feature(tool, cell, faults), outcome, "intervention")
    observations.append(probe)
    queries = row["queries"]
    descriptors = [feature(*point) for point in queries]
    forecasts = {name: direct_predictions(direct_posteriors(conditions, tool, typed=typed), queries)
                 for name, typed in (("direct", True), ("directCollapsed", False))}
    for name, model in models.items():
        model.restore(observations, 1)
        forecasts[name] = model.predict(descriptors)

    correction = next((index for index, record in enumerate(observations) if record.outcome and record.descriptor[-2:] == (1, 1)), None)
    changed = dict.fromkeys(models, False)
    if correction is not None:
        source = observations[correction]
        slots = {name: model._state_relations.clone() for name, model in models.items()}
        for name, model in models.items():
            model.correct(replace(source, outcome=3 - source.outcome))
            changed[name] = model.predict(descriptors) != forecasts[name]
            if name == "collapsed":
                assert not changed[name] and torch.equal(model._state_relations, slots[name])
        confirmed, replay = take(tools, counts, world, row["initialRecords"][correction]["point"], "recheck-class")
        assert confirmed == source.outcome
        for name, model in models.items():
            model.correct(source)
            assert torch.equal(model._state_relations, slots[name]) and model.predict(descriptors) == forecasts[name]
    else:
        confirmed, replay = take(tools, counts, world, row["intervention"], "recheck-isolate")
        assert confirmed == outcome
    return {**row, "interventionReceipt": packet, "correctionIndex": correction, "replayReceipt": replay,
            "forecasts": forecasts, "changedOnTypeCorrection": changed}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scores, failures = {}, {}
        for name, forecast in row["forecasts"].items():
            scores[name] = mean(sum((p - int(outcome == cls))**2 for cls, p in enumerate(values)) / 2
                                for values, outcome in zip(forecast, row["labels"], strict=True))
            failures[name] = mean((1 - values[0] - int(outcome != 0))**2 for values, outcome in zip(forecast, row["labels"], strict=True))
        for group in ("all", row["family"], row["validator"], row["transport"], row["targetOrder"], f"target-{row['target']}"):
            groups[group].append((scores, failures))

    def average(cohort, index):
        return {arm: mean(item[index][arm] for item in cohort) for arm in cohort[0][index]}

    scores = {group: average(items, 0) for group, items in groups.items()}
    rejection = {group: average(items, 1) for group, items in groups.items()}
    controls = ("collapsed", "events", "direct")
    gains = {name: scores["all"][name] - scores["all"]["typed"] for name in controls}
    intervals = {name: confidence_interval([item[name] - item["typed"] for item, _ in groups["all"]]) for name in controls}
    worst = max(score["typed"] - score[name] for group, score in scores.items() if group != "all" for name in controls)
    return {"scores": scores, "binaryScores": rejection, "candidate": {"gains": gains, "intervals": intervals,
            "worstGroupRegression": worst, "accepted": min(gains.values()) >= .01 and worst <= .005
            and min(bounds[0] for bounds in intervals.values()) > 0},
            "typeCorrections": sum(row["correctionIndex"] is not None for row in rows),
            "changedOnTypeCorrection": {name: sum(row["changedOnTypeCorrection"][name] for row in rows) for name in rows[0]["changedOnTypeCorrection"]}}


def run(release, weights, *, loader=restore, held=None, run_id=508):
    torch.set_num_threads(1)
    if held is None:
        held = held_worlds()
    counts = Counter()
    models, metadata = loader(weights)
    with TemporaryDirectory(prefix="rtm-typed-failures-") as directory:
        database = Path(directory) / "policy.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, held)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                initial = [prepare(tools, counts, world) for world in held]
                first = seal([row for row, *_ in initial])
                planned = [plan(item) for item in initial]
                plans = seal([row for row, *_ in planned])
                rows = [assess(tools, counts, models, item) for item in planned]
                sealed = seal(rows)
                for row in rows:
                    world, tool = row["world"], row["target"]
                    row["heldRecords"] = [take(tools, counts, world, point, f"held-{i}")[1] for i, point in enumerate(row["queries"])]
                    row["labels"] = [OUTCOMES.index(packet["classification"]) for packet in row["heldRecords"]]
                    row["family"] = held[world]
                    row["validator"] = "json-jsonschema" if world // 2 % 2 else "csv-sqlite"
                    row["transport"] = TRANSPORTS[(world + tool) % 2]
                    order, = db.execute("SELECT first FROM policies WHERE world=? AND tool=?", (world, tool)).fetchone()
                    row["targetOrder"] = f"first-{OUTCOMES[order]}"
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["heldRecords"]) + 2 for row in rows)
    return {"run": run_id, "releaseCommit": release, "weights": metadata, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": counts,
            "initialCommitment": first, "planCommitment": plans, "forecastCommitment": sealed,
            "summary": summarize(rows), "rows": rows}


def audit(artifact, *, runs=(508, 509), check=checked, scored_fields=()):
    assert artifact["run"] in runs
    rows = artifact["rows"]
    scored = {"heldRecords", "labels", "family", "validator", "transport", "targetOrder", *scored_fields}
    observed = {"interventionReceipt", "correctionIndex", "replayReceipt", "forecasts", "changedOnTypeCorrection"}
    for commitment, exclude in (("initialCommitment", observed | {"intervention"}), ("planCommitment", observed), ("forecastCommitment", set())):
        assert seal([{key: value for key, value in row.items() if key not in scored | exclude} for row in rows]) == artifact[commitment]
    counts, outcomes = Counter(), Counter()
    for row in rows:
        world = row["world"]
        observed_outcomes = []
        physical = []
        for record in row["initialRecords"]:
            observed_outcomes.append(check(record["response"], payload(world, record["point"], record["marker"])))
            physical.append(record["point"][0])
        assert row["intervention"] in row["approved"] and row["intervention"][2] in ISOLATED
        assert not {tuple(record["point"]) for record in row["initialRecords"]}.intersection(map(tuple, row["queries"]))
        assert row["intervention"] not in row["queries"]
        probe = check(row["interventionReceipt"], payload(world, row["intervention"], "isolate"))
        physical.append(row["intervention"][0])
        corrected = row["correctionIndex"]
        origin = row["intervention"] if corrected is None else row["initialRecords"][corrected]["point"]
        marker = "recheck-isolate" if corrected is None else "recheck-class"
        replay = check(row["replayReceipt"], payload(world, origin, marker))
        assert replay == (probe if corrected is None else observed_outcomes[corrected])
        assert not row["changedOnTypeCorrection"]["collapsed"]
        physical.append(origin[0])
        for index, (point, receipt, label) in enumerate(zip(row["queries"], row["heldRecords"], row["labels"], strict=True)):
            assert check(receipt, payload(world, point, f"held-{index}")) == label
            outcomes[OUTCOMES[label]] += 1
            physical.append(point[0])
        counts.update(TRANSPORTS[(world + tool) % 2] for tool in physical)
    assert counts == artifact["physicalCalls"] and sum(outcomes.values()) == artifact["heldRequests"]
    return {"verifiedWorlds": len(rows), "verifiedHeldRequests": sum(outcomes.values()), "physicalCalls": counts, "heldOutcomes": outcomes}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Typed sample validator", structured=True, payload_model=Sample)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(args.release_commit, args.weights)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))

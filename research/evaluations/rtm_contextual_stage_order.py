"""Verify transferred execution-order evidence on held native tools."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
from functools import cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from pydantic import BaseModel
from rtm_aligned_failure_training import (
    INVERSE_MASKS,
    MAPS,
    POLICIES,
    generate,
    restore,
)
from rtm_aligned_failure_transfer import target_weights
from rtm_coordinate_diagnostics import STAGES, observed_record
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_full_validation import CHECKS, observed_records, reserved_cell
from rtm_function_worlds import descriptor, native_result
from rtm_typed_failure_training import (
    CELLS,
    GATES,
    JOINT,
    OUTCOMES,
    TARGETS,
    TypedObservation,
    feature,
    policy_outcome,
)
from rtm_typed_failure_transfer import (
    TRANSPORTS,
    confidence_interval,
    native_limit,
    prepare,
    seal,
)
from torch.nn.functional import one_hot

from rtm_service.versioned_execution import (
    recover_stage_transitions,
    recover_versioned,
    request_identity,
)

RUN = 520
START = 120000
SPLIT = "rtm/520/context-dependent-order"
ROUTE = "/validate/envelope"
VERSION = "r520-policy-1"
PROFILES = ("préparation", "전처리", "検品", "archivo")
TOOLS = ("source-a", "source-b", "target-a", "target-b")
FAMILIES = {"constant": (0, 15), "single": (3, 5, 10, 12), "parity": (6, 9), "corner": (1, 2, 4, 7, 8, 11, 13, 14)}
DECISIONS = torch.tensor(tuple(product(range(16), repeat=2)))
ORDER_MASKS = torch.arange(16)
ORDER_PRIOR = torch.tensor([1 / (len(FAMILIES) * len(patterns)) for pattern in ORDER_MASKS
                            for patterns in FAMILIES.values() if pattern in patterns], dtype=torch.float64)
CHARTS = torch.tensor(MAPS)
SCORED = {"labels", "heldReceipts", "family", "alignment", "validator", "transport"}


class ValidationDocument(BaseModel):
    profile: Literal["préparation", "전처리", "検品", "archivo"]
    malformed: bool
    overflow: bool


class ValidationRequest(BaseModel):
    scenario: int
    tool: Literal["source-a", "source-b", "target-a", "target-b"]
    document: ValidationDocument
    correlation: str
    view: Literal["coordinate", "complete"] | None = None


SCHEMA = sha256(json.dumps(ValidationRequest.model_json_schema(), sort_keys=True).encode()).hexdigest()
API = {"openapi": "3.1.0", "info": {"title": "Contextual native validators", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": ValidationRequest.model_json_schema()}}}}}}}


def environments(start=START, split=SPLIT):
    cohorts = list(product(FAMILIES, (False, True))) * 3
    Random(split).shuffle(cohorts)
    return {start + block * 8 + i: cohort for block, cohort in enumerate(cohorts) for i in range(8)}


def policies_at(world, cohort, split):
    family, novel = cohort
    policies, chart = generate(world, novel=novel, split=split)
    rng = Random(f"{split}/order/{world}")
    return tuple((syntax, limit, rng.choice(FAMILIES[family]) if tool in TARGETS else 15 * (first - 1))
                 for tool, (syntax, limit, first) in enumerate(policies)), chart


def initialize(db, worlds, split):
    db.execute("""CREATE TABLE policies(world INTEGER, tool INTEGER, syntax INTEGER, maximum INTEGER,
                order_mask INTEGER, correspondence TEXT, PRIMARY KEY(world, tool))""")
    for world, cohort in worlds.items():
        policies, chart = policies_at(world, cohort, split)
        for tool, (syntax, limit, order) in enumerate(policies):
            mapping = MAPS[0]
            if tool in TARGETS:
                mapping = MAPS[chart]
                syntax, limit = INVERSE_MASKS[chart, [syntax, limit]].tolist()
            db.execute("INSERT INTO policies VALUES (?, ?, ?, ?, ?, ?)", (world, tool, syntax, limit, order, json.dumps(mapping)))
    db.commit()


def request(world, point, marker, mode="native"):
    tool, cell, faults = point
    args = {"scenario": world, "tool": TOOLS[tool], "correlation": marker,
            "document": {"profile": PROFILES[cell], "malformed": bool(faults & 1), "overflow": bool(faults & 2)}}
    if mode != "native":
        args["view"] = mode
    return args


def binding(args):
    scope = f"order-{args['scenario']}-{TOOLS.index(args['tool'])}"
    identity = request_identity(args, {})
    return scope, identity, sha256(f"{VERSION}/{identity}".encode()).hexdigest()


def terminal(first, bad):
    return next((stage for stage in (first, 3 - first) if bad & stage), 0)


def resolve(database, **args):
    world, tool = args["scenario"], TOOLS.index(args["tool"])
    artifact = args["document"]
    cell = PROFILES.index(artifact["profile"])
    mode = args.get("view")
    target = TARGETS[world // 4 % 2]
    if mode == "coordinate":
        assert (tool, artifact["malformed"], artifact["overflow"]) == (target, False, False)
    if mode == "complete":
        assert (tool, cell, artifact["malformed"], artifact["overflow"]) == (target, reserved_cell(world, target), True, True)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        syntax, maximum, order, mapping = db.execute(
            "SELECT syntax, maximum, order_mask, correspondence FROM policies WHERE world=? AND tool=?", (world, tool)
        ).fetchone()
        native_cell = json.loads(mapping)[cell]
        use_toml = bool(world // 2 % 2)
        strict = bool((syntax >> native_cell) & 1)
        parser = descriptor(0 if use_toml else 2, 0, 0, int(artifact["malformed"]))
        check = {
            1: lambda: bool(native_result(parser, strict, "sample", target=use_toml)),
            2: lambda: not native_limit(db, use_toml, artifact["overflow"], bool((maximum >> native_cell) & 1)),
        }
        first = 1 + ((order >> cell) & 1)
        failures = {}
        for stage in (first, 3 - first):
            failures[stage] = int(check[stage]())
            if failures[stage] and mode != "complete":
                break
    result = 0 if mode else next((stage for stage, failed in failures.items() if failed), 0)
    scope, identity, attempt = binding(args)
    receipt = {"scope": scope, "request_sha256": identity, "attempt": attempt, "policy_version": VERSION,
               "status": "completed", "outcome": int(result != 0)}
    if result:
        receipt["failure_code"] = OUTCOMES[result]
    packet = {"receipt": receipt}
    if mode:
        assert len(failures) == 2
        if mode == "coordinate":
            assert not any(failures.values())
            steps, values = list(STAGES), (native_cell & 1, native_cell >> 1)
        else:
            steps, values = [CHECKS[stage] for stage in failures], tuple(failures.values())
        packet.update(executed_steps=steps, executed_transitions=[[steps[0], 0, values[0]], [steps[1], values[0], values[1]]])
    return packet


def read_receipt(packet, args, point):
    scope, _, attempt = binding(args)
    query = {"payload": args, "context": {}, "schema_sha256": SCHEMA}
    mode = args.get("view")
    if not mode:
        receipt = recover_versioned(attempt, VERSION, lookup=lambda _: packet["receipt"], query=query, evidence_scope=scope)
        result = OUTCOMES.index(receipt.get("failure_code", "accepted"))
        assert receipt["outcome"] == int(result != 0)
        return result
    observed = recover_stage_transitions(attempt, VERSION, point[1], lookup=lambda _: packet, query=query, evidence_scope=scope)
    states = {stage: after for stage, _, after in observed["executed_transitions"]}
    if mode == "coordinate":
        assert observed["executed_steps"] == list(STAGES)
        return states[STAGES[0]] + 2 * states[STAGES[1]]
    assert states.keys() == set(CHECKS.values())
    return 4 * (observed["executed_steps"][0] == CHECKS[2]) + states[CHECKS[1]] + 2 * states[CHECKS[2]]


def take(tools, counts, world, point, marker, mode="native"):
    transport = TRANSPORTS[(world + point[0]) % 2]
    args = request(world, point, marker, mode)
    counts[transport] += 1
    packet = tools[transport](args)
    return read_receipt(packet, args, point), packet


@cache
def likelihood(action):
    mode, cell, faults = action
    if mode == "coordinate":
        return one_hot(CHARTS[:, cell], 4).T[:, :, None, None]
    syntax = (((DECISIONS[:, 0] >> cell) & 1) * (faults & 1))[:, None]
    limit = (((DECISIONS[:, 1] >> cell) & 1) * (faults & 2))[:, None]
    first = ((ORDER_MASKS >> cell) & 1)[None, :]
    first_failure = torch.where((syntax != 0) & (limit != 0), first + 1, syntax + limit)
    code = {"native": first_failure, "checks": 4 * first_failure + syntax + limit,
            "order": 2 * first_failure + first, "complete": 4 * first + syntax + limit}[mode]
    return one_hot(code, {"native": 3, "checks": 12, "order": 6, "complete": 8}[mode]).permute(2, 0, 1)[:, None]


def state(row, records):
    sources = [record for record in records if record.descriptor[:2].count(1)]
    weights, _ = target_weights(sources, row["target"])
    mass = weights.reshape(len(MAPS), len(DECISIONS), 2).sum(-1)[..., None] * ORDER_PRIOR
    points = {tuple(item["point"]): record.outcome for item, record in zip(row["initialRecords"], records, strict=False)}
    if "common" in row:
        points[tuple(row["common"])] = records[-1].outcome
    for (tool, cell, faults), result in points.items():
        if tool == row["target"]:
            mass = mass * likelihood(("native", cell, faults))[result]
    assert mass.sum() > 0
    return mass


def query_vectors(row):
    return torch.stack([likelihood(("native", cell, faults))[:, 0].permute(1, 2, 0)
                        for _, cell, faults in row["queries"]]).double()


def probabilities(mass, queries):
    if mass.sum() == 0:
        return None
    return (torch.einsum("po,qpoc->qc", mass.sum(0), queries) / mass.sum()).tolist()


def expected(mass, action, queries):
    branches = likelihood(action) * mass
    mass_by_result = branches.sum(dim=(1, 2, 3))
    joint = torch.einsum("rpo,qpoc->rqc", branches.sum(dim=1), queries)
    within = joint.square().sum(-1).mean(-1) / mass_by_result.clamp_min(1e-15)
    return round(float((mass_by_result - within).sum() / (2 * mass.sum())), 12)


def choose(row, mass, *, common=False):
    options = [("native", cell, faults) for _, cell, faults in row["approved"]
               if common or (row["target"], cell, faults) != tuple(row["common"])]
    queries = query_vectors(row)
    if common:
        return (row["target"], *min(options, key=lambda action: expected(mass, action, queries))[1:])
    reserved = row["reserved"]
    options += [("native", reserved, JOINT), *(("coordinate", cell, 0) for cell in CELLS), ("checks", reserved, JOINT)]
    advanced = [("order", reserved, JOINT), ("complete", reserved, JOINT)]
    scores = {action: expected(mass, action, queries) for action in (*options, *advanced)}
    baseline, candidate = min(options, key=scores.__getitem__), min((*options, *advanced), key=scores.__getitem__)
    return {"baseline": list(baseline), "candidate": list(candidate), "expectedGain": scores[baseline] - scores[candidate]}


def diagnostic_value(mode, signature):
    first, bad = 1 + (signature >> 2), signature & 3
    outcome = terminal(first, bad)
    return {"native": outcome, "order": 2 * outcome + first - 1, "checks": 4 * outcome + bad, "complete": signature}[mode]


def aligned_scores(row, model, records):
    model.restore(records, 1)
    query = torch.tensor([[feature(row["target"], 0, JOINT)]], dtype=torch.float32)
    return model.chart_scores(model._aligned, query)[0].double().softmax(dim=0)[:, None, None]


def evaluate(row, records, model, observed, signature, repeated):
    mass, queries = state(row, records), query_vectors(row)
    assert signature == repeated
    reserved = row["reserved"]
    normal = ("native", reserved, JOINT)
    assert observed[normal][0] == diagnostic_value("native", signature)
    forecasts = {}
    for name in ("baseline", "candidate"):
        action = tuple(row["plan"][name])
        mode, cell, faults = action
        if mode in ("native", "coordinate"):
            outcome, packet = observed[action]
        else:
            outcome = diagnostic_value(mode, signature)
            packet = observed[("complete", reserved, JOINT)][1]
        posterior = mass * likelihood(action)[outcome]
        forecasts[name] = probabilities(posterior, queries)
        assert forecasts[name] is not None
        if name == "candidate":
            group = packet["receipt"]["attempt"]
            if mode in ("complete", "checks"):
                extra = observed_records(row, ("full", cell, faults), signature, group)
            elif mode == "order":
                extra = observed_records(row, ("native", cell, faults), diagnostic_value("native", signature), group)
            else:
                extra = observed_records(row, action, outcome, group)
            forecasts["learned"] = probabilities(posterior * aligned_scores(row, model, [*records, *extra]), queries)
    for mode in ("native", "checks", "order", "complete"):
        forecasts[mode] = probabilities(mass * likelihood((mode, reserved, JOINT))[diagnostic_value(mode, signature)], queries)
    instrument = likelihood(("complete", reserved, JOINT))
    group = observed[("complete", reserved, JOINT)][1]["receipt"]["attempt"]
    evidence = observed_records(row, ("full", reserved, JOINT), signature, group)
    chart_weight = aligned_scores(row, model, [*records, *evidence])
    original = forecasts["complete"], probabilities(mass * instrument[signature] * chart_weight, queries)
    altered = [probabilities(mass * instrument[signature ^ 4] * weights, queries) for weights in (1, chart_weight)]
    restored = tuple(probabilities(mass * instrument[repeated] * weights, queries) for weights in (1, chart_weight))
    assert original == restored
    return forecasts, {"changed": tuple(altered) != original, "abstained": altered[0] is None}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scores = {arm: mean(sum((p - int(label == i)) ** 2 for i, p in enumerate(vector)) / 2
                            for label, vector in zip(row["labels"], estimates, strict=True))
                  for arm, estimates in row["forecasts"].items()}
        for key in ("all", row["family"], row["alignment"], row["validator"], row["transport"], f"target-{row['target']}"):
            groups[key].append(scores)
    totals = {key: {arm: mean(item[arm] for item in values) for arm in values[0]} for key, values in groups.items()}

    def gate(candidate, baseline):
        diffs = [item[baseline] - item[candidate] for item in groups["all"]]
        gain, interval = mean(diffs), confidence_interval(diffs)
        worst = max(item[candidate] - item[baseline] for key, item in totals.items() if key != "all")
        return {"gain": gain, "interval": interval, "worstGroupRegression": worst,
                "accepted": gain >= .01 and interval[0] > 0 and worst <= .005}

    return {"scores": totals, "planning": gate("candidate", "baseline"), "learned": gate("learned", "candidate"),
            "meanExpectedGain": mean(row["plan"]["expectedGain"] for row in rows),
            "orderSelected": sum(row["plan"]["candidate"][0] in ("order", "complete") for row in rows),
            "corrections": {key: sum(row["correction"][key] for row in rows) for key in ("changed", "abstained")}}


def collect(tools, counts, model, worlds):
    prepared = []
    for world in worlds:
        row, _, records = prepare(tools, counts, world, take_records=take)
        row["reserved"] = reserved_cell(world, row["target"])
        row["queries"] = [point for point in row["queries"] if point[1] != row["reserved"]]
        row["common"] = choose(row, state(row, records), common=True)
        actual, row["commonReceipt"] = take(tools, counts, world, row["common"], "isolate")
        records.append(observed_record("isolate", row["common"], actual))
        row["plan"] = choose(row, state(row, records))
        prepared.append((row, records))
    rows = [row for row, _ in prepared]
    plan_seal = seal(rows)
    for row, records in prepared:
        target, reserved = row["target"], row["reserved"]
        actions = [tuple(row["plan"][name]) for name in ("baseline", "candidate") if row["plan"][name][0] in ("native", "coordinate")]
        actions = dict.fromkeys([*actions, ("native", reserved, JOINT), ("complete", reserved, JOINT)])
        observed = {action: take(tools, counts, row["world"], (target, *action[1:]), f"probe-{index}", action[0])
                    for index, action in enumerate(actions)}
        repeated, row["repeatReceipt"] = take(tools, counts, row["world"], (target, reserved, JOINT), "repeat", "complete")
        signature = observed[("complete", reserved, JOINT)][0]
        row["probes"] = [[action, packet] for action, (_, packet) in observed.items()]
        row["forecasts"], row["correction"] = evaluate(row, records, model, observed, signature, repeated)
    prediction_seal = seal(rows)
    for row in rows:
        world, target = row["world"], row["target"]
        family, novel = worlds[world]
        native = [take(tools, counts, world, point, f"held-{index}") for index, point in enumerate(row["queries"])]
        row["labels"], row["heldReceipts"] = map(list, zip(*native, strict=True))
        row.update(family=family, alignment="swapped" if novel else "in-family",
                   validator="toml-jsonschema" if world // 2 % 2 else "base64-sqlite",
                   transport=TRANSPORTS[(world + target) % 2])
    return rows, plan_seal, prediction_seal


def run(release, training, model, worlds, split=SPLIT):
    counts = Counter()
    with TemporaryDirectory(prefix="rtm-contextual-stage-order-") as directory:
        database = Path(directory) / "policy.sqlite"
        with closing(sqlite3.connect(database)) as db:
            initialize(db, worlds, split)
        with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
              mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
            tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
            rows, plan, predictions = collect(tools, counts, model, worlds)
    return {"run": RUN, "releaseCommit": release, "training": training, "physicalCalls": counts, "planSeal": plan,
            "forecastSeal": predictions, "summary": summarize(rows), "rows": rows}


def audit(artifact, model, worlds, split=SPLIT):
    rows = artifact["rows"]
    predictions = {"probes", "repeatReceipt", "forecasts", "correction"}
    assert [row["world"] for row in rows] == list(worlds) and artifact["run"] == RUN
    for field, excluded in (("planSeal", SCORED | predictions), ("forecastSeal", SCORED)):
        assert seal([{key: val for key, val in row.items() if key not in excluded} for row in rows]) == artifact[field]
    counts = Counter()

    def replay(world, point, marker, packet, mode="native"):
        counts[TRANSPORTS[(world + point[0]) % 2]] += 1
        observed = read_receipt(packet, request(world, point, marker, mode), point)
        policies, chart = policies_at(world, worlds[world], split)
        tool, cell, faults = point
        syntax, limit, mask = policies[tool]
        bad = (((syntax >> cell) & 1) * (faults & 1)) + (((limit >> cell) & 1) * (faults & 2))
        order = 1 + ((mask >> cell) & 1)
        expected_value = {"native": terminal(order, bad), "complete": 4 * (order - 1) + bad,
                          "coordinate": MAPS[chart][cell]}[mode]
        assert observed == expected_value
        return observed

    for row in rows:
        world, target, reserved = row["world"], row["target"], row["reserved"]
        records = [TypedObservation(item["marker"], item["marker"], feature(*item["point"]),
                                    replay(world, item["point"], item["marker"], item["response"]))
                   for item in row["initialRecords"]]
        assert tuple(row["common"]) == choose(row, state({key: value for key, value in row.items() if key != "common"}, records), common=True)
        value = replay(world, row["common"], "isolate", row["commonReceipt"])
        records.append(observed_record("isolate", row["common"], value))
        assert choose(row, state(row, records)) == row["plan"]
        observed = {}
        for index, (action, packet) in enumerate(row["probes"]):
            assert [target, *action[1:]] not in row["queries"]
            observed[tuple(action)] = replay(world, (target, *action[1:]), f"probe-{index}", packet, action[0]), packet
        repeated = replay(world, (target, reserved, JOINT), "repeat", row["repeatReceipt"], "complete")
        signature = observed[("complete", reserved, JOINT)][0]
        assert evaluate(row, records, model, observed, signature, repeated) == (row["forecasts"], row["correction"])
        for i, (point, label, packet) in enumerate(zip(row["queries"], row["labels"], row["heldReceipts"], strict=True)):
            assert replay(world, point, f"held-{i}", packet) == label
    assert counts == artifact["physicalCalls"] and summarize(rows) == artifact["summary"]
    return {"worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": counts}


def integer_prior(source_evidence):
    counts = torch.zeros((2, 16, 16), dtype=torch.long)
    for source, points in enumerate(source_evidence):
        for syntax, limit, first in POLICIES:
            if syntax in GATES and limit in GATES and all(
                policy_outcome((syntax, limit, first), cell, faults) == value for cell, faults, value in points
            ):
                counts[source, syntax, limit] += 1
    totals = counts.sum(dim=(-2, -1))
    assert (totals > 0).all()
    inverse = INVERSE_MASKS
    mapped = counts[:, inverse[:, :, None], inverse[:, None, :]]
    syntax = mapped.sum(dim=-1, keepdim=True)
    limit = mapped.sum(dim=-2, keepdim=True)
    # Copy 17/20 and randomly choose one of sixteen masks with probability 3/20.
    # Every term below uses common denominator 320**2 * totals[0] * totals[1].
    copied, fallback = 272, 3
    uniform = fallback * totals[:, None, None, None]
    marginal_s, marginal_l = copied * syntax + uniform, copied * limit + uniform
    joint = copied**2 * mapped + copied * fallback * (syntax + limit) + fallback * uniform
    common = joint[0] * totals[1] + joint[1] * totals[0] + marginal_s[0] * marginal_l[1] + marginal_s[1] * marginal_l[0]
    order = torch.tensor([8 // len(patterns) for pattern in range(16) for patterns in FAMILIES.values()
                          if pattern in patterns])
    return common.reshape(len(MAPS), len(DECISIONS), 1) * order


def projection_audit():
    for cell in CELLS:
        complete = likelihood(("complete", cell, JOINT))
        assert (complete.sum(0) == 1).all()
        for mode in ("native", "checks", "order"):
            expected_values = likelihood((mode, cell, JOINT))
            merged = torch.zeros_like(expected_values)
            for signature, branch in enumerate(complete):
                merged[diagnostic_value(mode, signature)] += branch
            assert torch.equal(merged, expected_values)
    weights = {pattern: Fraction(1, len(FAMILIES) * len(group)) for group in FAMILIES.values() for pattern in group}
    same_first = {
        str(other): str(sum(weight for pattern, weight in weights.items() if (pattern & 1) == ((pattern >> other) & 1)))
        for other in (1, 2, 3)
    }
    return {"verifiedPartitions": len(DECISIONS) * len(ORDER_MASKS) * len(CELLS),
            "priorSameOrderAsCellZero": same_first}


def exact_probabilities(mass, queries):
    total = int(mass.sum())
    if not total:
        return None
    counts = (mass.sum(0)[None, :, :, None] * queries).sum(dim=(1, 2))
    return [[str(Fraction(value, total)) for value in row] for row in counts.tolist()]


def integer_replay(row):
    world, target = row["world"], row["target"]
    sources = [[], []]
    target_evidence = []
    for item in row["initialRecords"]:
        point = item["point"]
        value = read_receipt(item["response"], request(world, point, item["marker"]), point)
        tool, cell, faults = point
        if tool == target:
            target_evidence.append((cell, faults, value))
        elif tool in (0, 1):
            sources[tool].append((cell, faults, value))
    mass = integer_prior(sources)
    common = row["common"]
    value = read_receipt(row["commonReceipt"], request(world, common, "isolate"), common)
    for cell, faults, observed in (*target_evidence, (*common[1:], value)):
        mass *= likelihood(("native", cell, faults))[observed]
    observations = {tuple(action): read_receipt(packet, request(world, (target, *action[1:]), f"probe-{index}", action[0]),
                                                 (target, *action[1:]))
                    for index, (action, packet) in enumerate(row["probes"])}
    full = ("complete", row["reserved"], JOINT)
    signature = observations[full]
    queries = query_vectors(row).long()

    def predict(action):
        result = observations.get(action)
        if result is None:
            result = diagnostic_value(action[0], signature)
        return exact_probabilities(mass * likelihood(action)[result], queries)

    direct = {arm: predict(tuple(row["plan"][arm])) for arm in ("baseline", "candidate")}
    direct.update({mode: predict((mode, row["reserved"], JOINT)) for mode in ("native", "checks", "order", "complete")})
    altered = exact_probabilities(mass * likelihood(full)[signature ^ 4], queries)
    return direct, altered != direct["complete"]


def exact_audit(mac, gb10):
    for field in ("releaseCommit", "training", "planSeal", "physicalCalls"):
        assert mac[field] == gb10[field]
    rows, differences = [], defaultdict(float)
    classifications_differ = 0
    for left, right in zip(mac["rows"], gb10["rows"], strict=True):
        assert {key: value for key, value in left.items() if key not in ("forecasts", "correction")} == {
            key: value for key, value in right.items() if key not in ("forecasts", "correction")
        }
        classifications_differ += left["correction"] != right["correction"]
        exact, changed = integer_replay(left)
        rows.append({"world": left["world"], "direct": exact, "changed": changed})
        for arm, a in left["forecasts"].items():
            b = right["forecasts"][arm]
            for i, (first, second) in enumerate(zip(a, b, strict=True)):
                for j, (x, y) in enumerate(zip(first, second, strict=True)):
                    kind = "learned" if arm == "learned" else "direct"
                    differences[kind] = max(differences[kind], abs(x - y))
                    if arm != "learned":
                        probability = float(Fraction(exact[arm][i][j]))
                        differences["originalVsExact"] = max(differences["originalVsExact"], abs(x - probability), abs(y - probability))
    assert differences["originalVsExact"] <= 1e-12 and differences["learned"] <= 2e-6
    return {"worlds": len(rows), "rationalForecastSeal": seal(rows), "maximumDifferences": dict(differences),
            "fullForecastSealsMatch": mac["forecastSeal"] == gb10["forecastSeal"],
            "rawCorrectionFlagsDiffer": classifications_differ, "exactDirectCorrectionsChanged": sum(row["changed"] for row in rows),
            **projection_audit()}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Contextual native validators",
              structured=True, payload_model=ValidationRequest)
    else:
        parser = argparse.ArgumentParser()
        operation = parser.add_mutually_exclusive_group(required=True)
        operation.add_argument("--release-commit")
        operation.add_argument("--audit", type=Path)
        operation.add_argument("--exact-audit", type=Path, nargs=2, metavar=("MAC", "GB10"))
        parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
        args = parser.parse_args()
        torch.set_num_threads(1)
        if args.exact_audit:
            result = exact_audit(*(json.loads(path.read_text()) for path in args.exact_audit))
        else:
            memories, training = restore(args.weights)
            model = memories["typed"]
            worlds = environments()
            result = audit(json.loads(args.audit.read_text()), model, worlds) if args.audit else run(args.release_commit, training, model, worlds)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))

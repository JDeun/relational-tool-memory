"""Choose and score two approved follow-ups using real native tool receipts."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_aligned_failure_training import MAPS, generate, restore
from rtm_aligned_failure_transfer import checked, select_probe, target_weights
from rtm_coordinate_diagnostics import (
    API,
    CLASS,
    COORDINATES,
    checked_diagnostic,
    install,
    observed_record,
    read,
    resolve,
    take,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool
from rtm_typed_failure_training import (
    CELLS,
    JOINT,
    TypedObservation,
    feature,
    policy_outcome,
)
from rtm_typed_failure_transfer import (
    ROUTE,
    TRANSPORTS,
    confidence_interval,
    held_worlds,
    payload,
    prepare,
    seal,
)
from torch.nn.functional import one_hot, pad

RUN = 517
START = 116000
SPLIT = "rtm/517/native-coordinate"
ARMS = ("nativeGreedy", "mixedGreedy", "nativeLookahead", "mixedLookahead")
PRIMARY = "mixedLookahead"


class Planner:
    def __init__(self, row, records):
        self.target = row["target"]
        self.mass, _ = target_weights(records, self.target)
        first = tuple(row["intervention"])
        self.actions = tuple(
            (cell, faults) for tool, cell, faults in row["approved"] if (tool, cell, faults) != first
        ) + tuple((cell, 0) for cell in CELLS)
        charts, policies = self.mass.shape
        self.masks = torch.stack([
            one_hot(COORDINATES[:, cell], 4).T[:, :, None].expand(4, charts, policies)
            if faults == 0 else pad(CLASS[4 * cell + faults].T, (0, 0, 0, 1))[:, None, :].expand(4, charts, policies)
            for cell, faults in self.actions
        ]).double()
        self.query_vectors = CLASS[[4 * cell + faults for _, cell, faults in row["queries"]]]

    def restricted(self, mass, index, outcome):
        return mass * self.masks[index, outcome]

    def weighted_loss(self, branches):
        """Return summed posterior Brier weighted by each branch's prior mass."""
        mass = branches.sum(dim=(-1, -2))
        outcome_mass = torch.einsum("...p,qpc->...qc", branches.sum(dim=-2), self.query_vectors)
        squared = outcome_mass.square().sum(dim=-1).mean(dim=-1)
        return ((mass - squared / mass.clamp_min(1e-15)) / 2).sum(dim=-1)

    def candidates(self, arm):
        return [index for index, (_, faults) in enumerate(self.actions)
                if faults or arm.startswith("mixed")]

    def choose(self, mass, candidates):
        losses = self.weighted_loss(self.masks[candidates] * mass)
        offset = min(range(len(candidates)), key=lambda index: (round(float(losses[index] / mass.sum()), 12), index))
        return candidates[offset], losses[offset]

    def start(self, arm):
        candidates = self.candidates(arm)
        if arm.endswith("Greedy"):
            index, loss = self.choose(self.mass, candidates)
            return index, float(loss / self.mass.sum())
        scores = {}
        for index in candidates:
            rest = [other for other in candidates if other != index]
            branches = self.masks[index] * self.mass
            loss = sum(float(self.choose(branch, rest)[1]) for branch in branches if branch.sum() > 0)
            scores[index] = loss / float(self.mass.sum())
        index = min(candidates, key=lambda item: (round(scores[item], 12), item))
        return index, scores[index]

    def next(self, arm, index, outcome):
        candidates = [other for other in self.candidates(arm) if other != index]
        return self.choose(self.restricted(self.mass, index, outcome), candidates)[0]

    def point(self, index):
        return self.target, *self.actions[index]


def marker(index):
    return f"followup-{index}"


def assess(row, records, planner, observed, model):
    forecasts = {}
    for arm, indexes in row["paths"].items():
        mass = planner.mass
        for index in indexes:
            mass = planner.restricted(mass, index, observed[index])
        assert mass.sum() > 0
        forecasts[arm] = read(mass, row)
    records = list(records)
    for index in row["paths"][PRIMARY]:
        point = planner.point(index)
        if point[-1]:
            records.append(observed_record(marker(index), point, observed[index]))
    model.restore(records, 1)
    query = torch.tensor([[feature(row["target"], 0, JOINT)]], dtype=torch.float32)
    multipliers = model.chart_scores(model._aligned, query)[0].double().softmax(dim=0)[:, None]
    return forecasts, multipliers


def forecast_path(row, planner, observed, multipliers):
    mass = planner.mass
    for index in row["paths"][PRIMARY]:
        mass = planner.restricted(mass, index, observed[index])
    return (read(mass, row), read(mass * multipliers, row)) if mass.sum() > 0 else None


def correction(row, planner, observed, multipliers, index, recovered):
    original = forecast_path(row, planner, observed, multipliers)
    altered = forecast_path(row, planner, {**observed, index: observed[index] ^ 1}, multipliers)
    restored = forecast_path(row, planner, {**observed, index: recovered}, multipliers)
    assert original == restored
    return {"changed": original != altered, "abstainedOnConflict": altered is None}


def read_action(tools, counts, row, planner, evidence, index):
    if index not in evidence:
        point = planner.point(index)
        evidence[index] = take(tools, counts, row["world"], point, marker(index), diagnostic=point[-1] == 0)
    return evidence[index][0]


def scores(rows):
    groups = defaultdict(list)
    for row in rows:
        losses = {
            name: mean(sum((p - int(label == cls)) ** 2 for cls, p in enumerate(vector)) / 2
                       for label, vector in zip(row["labels"], estimates, strict=True))
            for name, estimates in row["forecasts"].items()
        }
        for group in ("all", row["family"], row["validator"], row["transport"], f"target-{row['target']}"):
            groups[group].append(losses)
    totals = {group: {name: mean(item[name] for item in members) for name in members[0]}
              for group, members in groups.items()}

    def gate(candidate, controls):
        pairs = {name: [item[name] - item[candidate] for item in groups["all"]] for name in controls}
        gains = {name: mean(values) for name, values in pairs.items()}
        intervals = {name: confidence_interval(values) for name, values in pairs.items()}
        worst = max(totals[group][candidate] - totals[group][name]
                    for group in totals if group != "all" for name in controls)
        return {"gains": gains, "intervals": intervals, "worstGroupRegression": worst,
                "accepted": min(gains.values()) >= .01 and min(bounds[0] for bounds in intervals.values()) > 0 and worst <= .005}

    return {
        "scores": totals,
        "planning": gate(PRIMARY, ("nativeLookahead", "mixedGreedy")),
        "learnedReadout": gate("learnedMixedLookahead", (PRIMARY,)),
        "diagnosticsByArm": {
            arm: sum(index >= len(row["approved"]) - 1 for row in rows for index in row["paths"][arm])
            for arm in ARMS
        },
        "firstActionsChangedByLookahead": sum(row["paths"][PRIMARY][0] != row["paths"]["mixedGreedy"][0] for row in rows),
        "correctionChecks": sum("correction" in row for row in rows),
        "changedOnCorrection": sum(row["correction"]["changed"] for row in rows if "correction" in row),
        "abstainedOnConflict": sum(row["correction"]["abstainedOnConflict"] for row in rows if "correction" in row),
    }


def collect(tools, counts, rows, worlds, model):
    initial = [prepare(tools, counts, world, take_records=take) for world in worlds]
    for row, _, records in initial:
        row["intervention"] = select_probe(row, records)
        seen, row["commonReceipt"] = take(tools, counts, row["world"], row["intervention"], "isolate")
        records.append(observed_record("isolate", row["intervention"], seen))
        rows.append(row)
    prepared = [(row, records, Planner(row, records), {}) for row, _, records in initial]
    for row, _, planner, _ in prepared:
        choices = {arm: planner.start(arm) for arm in ARMS}
        row["first"] = {arm: [index, round(loss, 12)] for arm, (index, loss) in choices.items()}
    plan_seal = seal(rows)
    for row, _, planner, evidence in prepared:
        row["paths"] = {}
        for arm, (index, _) in row["first"].items():
            observed = read_action(tools, counts, row, planner, evidence, index)
            row["paths"][arm] = [index, planner.next(arm, index, observed)]
    followup_seal = seal(rows)
    for row, records, planner, evidence in prepared:
        for path in row["paths"].values():
            read_action(tools, counts, row, planner, evidence, path[-1])
        observed = {index: result for index, (result, _) in evidence.items()}
        row["forecasts"], multipliers = assess(row, records, planner, observed, model)
        direct, learned = forecast_path(row, planner, observed, multipliers)
        assert direct == row["forecasts"][PRIMARY]
        row["forecasts"]["learnedMixedLookahead"] = learned
        row["evidence"] = {str(index): packet for index, (_, packet) in sorted(evidence.items())}
        diagnostic = next((index for index in row["paths"][PRIMARY] if planner.point(index)[-1] == 0), None)
        if diagnostic is not None:
            point = planner.point(diagnostic)
            recovered, proof = take(tools, counts, row["world"], point, "independent-correction", diagnostic=True)
            assert recovered == observed[diagnostic]
            row["correction"] = {"index": diagnostic, "receipt": proof,
                                 **correction(row, planner, observed, multipliers, diagnostic, recovered)}
    prediction_seal = seal(rows)
    for row in rows:
        world = row["world"]
        actual = [take(tools, counts, world, point, f"held-{i}") for i, point in enumerate(row["queries"])]
        row["labels"], row["heldRecords"] = map(list, zip(*actual, strict=True))
        row["family"] = worlds[world]
        row["validator"] = "json-jsonschema" if world // 2 % 2 else "csv-sqlite"
        row["transport"] = TRANSPORTS[(world + row["target"]) % 2]
    return plan_seal, followup_seal, prediction_seal


def audit(artifact, model):
    rows = artifact["rows"]
    scored = {"labels", "heldRecords", "family", "validator", "transport"}
    predictions = {"forecasts", "evidence", "correction"}
    for field, fields in (("firstPlanSeal", scored | predictions | {"paths"}),
                          ("secondPlanSeal", scored | predictions), ("forecastSeal", scored)):
        assert seal([{key: value for key, value in row.items() if key not in fields} for row in rows]) == artifact[field]
    counts = Counter()
    worlds = held_worlds(start=START, seed=SPLIT)
    assert artifact["run"] == RUN and list(worlds) == [row["world"] for row in rows]

    def verify(world, point, marker, packet, *, diagnostic=False):
        args = payload(world, point, marker)
        counts[TRANSPORTS[(world + point[0]) % 2]] += 1
        if diagnostic:
            args["diagnostic"] = "context"
            return checked_diagnostic(packet, args, point[1])
        return checked(packet, args)

    for row in rows:
        world = row["world"]
        assert row["family"] == worlds[world]
        records = [
            TypedObservation(item["marker"], item["marker"], feature(*item["point"]),
                             verify(world, item["point"], item["marker"], item["response"]))
            for item in row["initialRecords"]
        ]
        common = row["intervention"]
        assert tuple(common) == tuple(select_probe(row, records))
        seen = verify(world, common, "isolate", row["commonReceipt"])
        records.append(observed_record("isolate", common, seen))
        planner = Planner(row, records)
        observed = {}
        policies, chart = generate(world, novel=row["family"] == "novelConditions", split=SPLIT)
        for encoded, receipt in row["evidence"].items():
            index = int(encoded)
            point = planner.point(index)
            assert list(point) not in row["queries"] and list(point) != common
            observed[index] = verify(world, point, marker(index), receipt, diagnostic=point[-1] == 0)
            if point[-1] == 0:
                assert observed[index] == MAPS[chart][point[1]]
        assert observed.keys() == {index for path in row["paths"].values() for index in path}
        for arm, path in row["paths"].items():
            first, second = path
            assert len(set(path)) == 2
            expected_index, expected_loss = planner.start(arm)
            assert row["first"][arm] == [expected_index, round(expected_loss, 12)] and first == expected_index
            assert second == planner.next(arm, first, observed[first])
        forecasts, multipliers = assess(row, records, planner, observed, model)
        forecasts["learnedMixedLookahead"] = forecast_path(row, planner, observed, multipliers)[1]
        assert forecasts == row["forecasts"]
        if "correction" in row:
            check = row["correction"]
            index = check["index"]
            assert index in row["paths"][PRIMARY]
            value = verify(world, planner.point(index), "independent-correction", check["receipt"], diagnostic=True)
            assert value == observed[index]
            assert all(check[key] == result for key, result in correction(row, planner, observed, multipliers, index, value).items())
        for i, (point, label, packet) in enumerate(zip(row["queries"], row["labels"], row["heldRecords"], strict=True)):
            tool, cell, faults = point
            assert verify(world, point, f"held-{i}", packet) == label == policy_outcome(policies[tool], cell, faults)
    assert counts == artifact["physicalCalls"]
    assert artifact["heldRequests"] == sum(len(row["labels"]) for row in rows)
    assert scores(rows) == artifact["summary"]
    return {"worlds": len(rows), "heldRequests": artifact["heldRequests"], "physicalCalls": counts}


def compare(mac, gb10):
    for key in ("releaseCommit", "training", "firstPlanSeal", "secondPlanSeal", "physicalCalls"):
        assert mac[key] == gb10[key]
    learned = "learnedMixedLookahead"
    maximum_difference = 0
    direct = []
    for left, right in zip(mac["rows"], gb10["rows"], strict=True):
        for a, b in zip(left["forecasts"][learned], right["forecasts"][learned], strict=True):
            maximum_difference = max(maximum_difference, *(abs(x - y) for x, y in zip(a, b, strict=True)))
        evidence = [{**row, "forecasts": {key: value for key, value in row["forecasts"].items() if key != learned}}
                    for row in (left, right)]
        assert evidence[0] == evidence[1]
        scored = {"labels", "heldRecords", "family", "validator", "transport"}
        direct.append({key: value for key, value in evidence[0].items() if key not in scored})
    assert maximum_difference <= 2e-6
    return {
        "releaseCommit": mac["releaseCommit"],
        "verifiedWorlds": len(direct),
        "directForecastSeal": seal(direct),
        "fullForecastSealsMatch": mac["forecastSeal"] == gb10["forecastSeal"],
        "maxLearnedProbabilityDifference": maximum_difference,
        "expectedBrierWithinPlannerModel": {
            arm: mean(row["first"][arm][1] for row in gb10["rows"]) for arm in ("nativeLookahead", PRIMARY)
        },
    }


def run(release, training, model):
    worlds = held_worlds(start=START, seed=SPLIT)
    counts, rows = Counter(), []
    with TemporaryDirectory(prefix="rtm-sequential-interventions-") as directory:
        database = Path(directory) / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, worlds, split=SPLIT)
        script = str(Path(__file__).with_name("rtm_coordinate_diagnostics.py"))
        with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
              mcp_tool(script, arguments=(str(database),), structured=True) as mcp):
            tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
            first, second, forecast = collect(tools, counts, rows, worlds, model)
    return {"run": RUN, "releaseCommit": release, "training": training, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": counts,
            "firstPlanSeal": first, "secondPlanSeal": second, "forecastSeal": forecast,
            "summary": scores(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--release-commit")
    operation.add_argument("--audit", type=Path)
    operation.add_argument("--compare", type=Path, nargs=2, metavar=("MAC", "GB10"))
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.compare:
        result = compare(*(json.loads(path.read_text()) for path in args.compare))
    else:
        memories, training = restore(args.weights)
        model = memories["typed"]
        result = audit(json.loads(args.audit.read_text()), model) if args.audit else run(args.release_commit, training, model)
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))

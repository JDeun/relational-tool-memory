"""Compare learned source choices using actual OpenAPI and MCP parser executions."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from functools import cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_discovered_learned_memory import measures, policy_source
from rtm_function_worlds import descriptor, native_result
from rtm_partial_source_transfer import ARCHITECTURES, compatible, partial_world
from rtm_policy_workload import expected_brier_gain
from rtm_source_reading_plan import (
    HELD_PER_GROUP,
    confidence_interval,
    mixed_posterior,
    predict,
    source_candidates,
)
from rtm_sparse_policy_transfer import (
    CELLS,
    DEVELOPMENT,
    TARGETS,
    RuleControls,
    effects,
    restore_training,
    table,
)
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

from rtm_model.memory import Observation

TRAINING_COMMIT = "a063cc6582d46b9e8193585daefe3be16e67c791"
CONTROLS = ("events", "empirical", "fewest_observed")


def shift_targets(policies, axis):
    changed = [table(policies[kind][0], tuple(value ^ (axis == i) for i, value in enumerate(effects(policies[kind]))))
               for kind in TARGETS]
    return (*policies[:2], *changed)


def environment(number):
    shifted = number >= HELD_PER_GROUP
    group = "shifted" if shifted else "stable"
    policies, support = partial_world(f"transport-478-{group}", number, shifted=shifted)
    rng = Random(f"rtm/478/common-effect/{number}")
    if shifted and rng.random() < .4:
        policies = shift_targets(policies, rng.randrange(3))
    return policies, support


def transport_label(world, kind, profile, malformed, marker, *, scenario=environment):
    policies, _ = scenario(world)
    with closing(policy_source()) as db:
        a, b = measures(db, profile)
    return int(native_result(descriptor(kind, a, b, malformed), bool(policies[kind][a + 2 * b]), marker, target=True))


class HistoricalPolicies:
    def __init__(self, development):
        self.rules = RuleControls(development)

    @cache
    def distribution(self, kind, left, right, anchor):
        states, _, weights = self.rules.policy_weights(kind, (left, right), {0: anchor})
        total = sum(weights)
        return tuple(zip(states, (value / total for value in weights), strict=True))

    def posterior(self, visible):
        states = []
        for left, right in product(*(compatible(known) for known in visible[:2])):
            targets = [[(bits, mass) for bits, mass in self.distribution(kind, left, right, visible[kind][0])
                        if all(bits[cell] == value for cell, value in visible[kind].items())] for kind in TARGETS]
            states.extend(((*left, *right, *first, *second), first_mass * second_mass)
                          for (first, first_mass), (second, second_mass) in product(*targets))
        return states


def observation(marker, kind, cell, malformed, outcome):
    return Observation(marker, marker, descriptor(kind, cell & 1, cell >> 1, malformed),
                       outcome, "intervention" if cell else "observation")


def prior_gain(states, actions, points):
    demand = [int(i in points) / len(points) for i in range(16)]
    total = sum(mass for _, mass in states)
    weighted = [(bits, mass / total) for bits, mass in states]
    return {action: expected_brier_gain(weighted, action, demand) for action in actions}


def memory_gain(memory, records, descriptors, states, actions):
    pairs = predict(states, actions)
    memory.replace_observations(records)
    revision = memory.revision
    original = memory.predict(descriptors)
    gains = {}
    for point, p in zip(actions, pairs, strict=True):
        kind, cell = divmod(point, 4)
        branches = []
        for result in (0, 1):
            imagined = observation("imagined", kind, cell, 1, result)
            memory.restore((*records, imagined), revision)
            branches.append(memory.predict(descriptors))
        gains[point] = p * (1 - p) * mean((first - second) ** 2 for first, second in zip(*branches, strict=True))
    memory.restore(records, revision)
    assert set(memory.observations) == set(records) and memory.predict(descriptors) == original
    return gains, original


def collect_plan(tools, counts, models, history, number, support, run):
    visible = [{} for _ in range(4)]
    records = []
    for kind, cell, malformed in sorted(support):
        marker = f"known-{number}-{kind}-{cell}-{malformed}"
        result = execute(tools, counts, number, kind, cell, malformed, marker)
        records.append(observation(marker, kind, cell, malformed, result))
        if malformed:
            visible[kind][cell] = result
    points = [4 * kind + cell for kind in TARGETS for cell in CELLS if cell not in visible[kind]]
    descriptors = [descriptor(kind, cell & 1, cell >> 1, 1) for kind, cell in (divmod(point, 4) for point in points)]
    actions = source_candidates(visible)
    if number % 3 == 0:
        actions.remove(Random(f"rtm/{run}/approved/{number}").choice(actions))
    states = history.posterior(visible)
    known_family = mixed_posterior(visible)
    scores = {"empirical": prior_gain(states, actions, points), "known_family": prior_gain(known_family, actions, points)}
    baseline = {"common": predict(states, points)}
    for name, memory in models.items():
        scores[name], baseline[name] = memory_gain(memory, records, descriptors, states, actions)
    choices = {name: max(actions, key=lambda point: (round(values[point], 9), -point)) for name, values in scores.items()}
    choices["fewest_observed"] = min(actions, key=lambda point: (len(visible[point // 4]), point))
    plan = {"world": number, "group": "stable" if number < HELD_PER_GROUP else "shifted", "approved": actions,
            "records": [record.__dict__ for record in records], "points": points, "selected": choices, "before": baseline,
            "values": {name: list(values.items()) for name, values in scores.items()}}
    return plan, records, descriptors, states


def execute_plan(tools, counts, models, plan, records, descriptors, states):
    number = plan["world"]
    forecasts = {}
    for name, point in plan["selected"].items():
        assert point in plan["approved"]
        kind, cell = divmod(point, 4)
        marker = f"selected-{number}-{name}"
        outcome = execute(tools, counts, number, kind, cell, 1, marker)
        conditioned = [(bits, mass) for bits, mass in states if bits[point] == outcome]
        forecast = {"observed": outcome, "common": predict(conditioned, plan["points"])}
        if name in models:
            memory = models[name]
            memory.replace_observations(records)
            receipt = observation(marker, kind, cell, 1, outcome)
            memory.observe(receipt)
            forecast["native"] = memory.predict(descriptors)
            if name == "pairs":
                saved = memory._state_relations.clone()
                wrong = memory.correct(replace(receipt, rejected=1 - outcome))
                forecast["changedOnCorrection"] = memory.predict(descriptors) != forecast["native"]
                rechecked = execute(tools, counts, number, kind, cell, 1, f"recheck-{number}")
                assert rechecked == outcome and memory.correct(replace(receipt, rejected=rechecked)) == wrong + 1
                assert torch.equal(memory._state_relations, saved) and memory.predict(descriptors) == forecast["native"]
                if "frozen" in models:
                    models["frozen"].replace_observations((*records, receipt))
                    forecast["frozenMatched"] = models["frozen"].predict(descriptors)
        forecasts[name] = forecast
    return {**plan, "forecasts": forecasts}


def case_losses(row, selected):
    methods = {name: value["common"] for name, value in row["forecasts"].items()}
    methods["no_read"] = row["before"]["common"]
    methods.update({name + "_native": value["native"] for name, value in row["forecasts"].items() if "native" in value})
    if "frozenMatched" in row["forecasts"]["pairs"]:
        methods["frozen_matched"] = row["forecasts"]["pairs"]["frozenMatched"]
    return {name: mean((values[i] - row["labels"][i]) ** 2 for i in selected) for name, values in methods.items()}


def summarize(rows, controls=CONTROLS):
    cohorts = defaultdict(list)
    for row in rows:
        all_losses = case_losses(row, range(len(row["points"])))
        cohorts["all"].append(all_losses)
        cohorts[row["group"]].append(all_losses)
        for kind in TARGETS:
            losses = case_losses(row, [i for i, point in enumerate(row["points"]) if point // 4 == kind])
            cohorts[f"target/{kind}"].append(losses)
            cohorts[TRANSPORTS[(row["world"] + kind) % 2]].append(losses)
    scores = {group: {name: mean(case[name] for case in cases) for name in cases[0]} for group, cases in cohorts.items()}
    intervals = {name: confidence_interval([case[name] - case["pairs"] for case in cohorts["all"]]) for name in controls}
    gates = {"sameBudgetGain": all(scores["all"][name] - scores["all"]["pairs"] >= .01 for name in controls),
             "groupBound": all(values["pairs"] - values[name] <= .005 for group, values in scores.items()
                               if group != "all" for name in controls),
             "pairedInterval": all(interval[0] > 0 for interval in intervals.values()),
             "internalReadout": scores["all"]["pairs"] - scores["all"]["pairs_native"] >= .01}
    return scores, intervals, gates


def seal(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def trial(models, history, scenario, script, run):
    counts = Counter()
    label = partial(transport_label, scenario=scenario)
    with http_tool(label, published=API, endpoint=ROUTE) as http, mcp_tool(script) as mcp:
        tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
        plans = [collect_plan(tools, counts, models, history, number, scenario(number)[1], run)
                 for number in range(2 * HELD_PER_GROUP)]
        decision = seal([plan for plan, _, _, _ in plans])
        rows = [execute_plan(tools, counts, models, *plan) for plan in plans]
        forecast = seal(rows)
        for row in rows:
            number = row["world"]
            row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}")
                             for point in row["points"]]
    return {"run": run, "worlds": len(rows),
            "decisionCommitment": decision, "forecastCommitment": forecast, "actualCalls": counts,
            "heldRequests": sum(len(row["labels"]) for row in rows), "probeCallsPerArm": len(rows), "correctionRechecks": len(rows),
            "rows": rows}


def evaluate(weights, release):
    torch.set_num_threads(1)
    models, training = restore_training(weights, TRAINING_COMMIT, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", i) for i in range(DEVELOPMENT)])
    result = trial(models, history, environment, __file__, 478)
    scores, intervals, gates = summarize(result["rows"])
    return {**result, "releaseCommit": release, "weightSha256": training["weightSha256"], "scores": scores,
            "pairedIntervals": intervals, "gates": gates, "accepted": all(gates.values())}


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio"]:
        stdio(transport_label, name="Partial-source tool acquisition")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.weights, args.release_commit), separators=(",", ":"), sort_keys=True))

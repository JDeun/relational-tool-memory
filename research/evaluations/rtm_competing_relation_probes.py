"""Test which physical reading distinguishes persistent, changed and absent relations."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_source_acquisition import (
    HistoricalPolicies,
    memory_gain,
    observation,
    prior_gain,
    seal,
    transport_label,
)
from rtm_partial_source_transfer import ARCHITECTURES, compatible, partial_world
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

FROZEN = "fcb2b762d4c8df7f9cfb6475585eb5f25d358f0c"
WORLDS_PER_GROUP = 64
GROUPS = ("persistent", "reversed", "independent")
PRIORS = {"persistent": .4, **{f"reverse/{axis}": .4 / 3 for axis in range(3)}, "independent": .2}
REVERSALS = {"persistent": (), "independent": None, **{f"reverse/{axis}": (axis,) for axis in range(3)}}
AXES = ((0, 1, 0, 1), (0, 0, 1, 1), (0, 0, 0, 1))
CONTROLS = ("source", "witness", "persistent", "memory")


def reverse_effect(bits, axis):
    return tuple(bit ^ mask for bit, mask in zip(bits, AXES[axis], strict=True))


def reverse_effects(bits, axes):
    for axis in axes:
        bits = reverse_effect(bits, axis)
    return bits


def held_group(number):
    return GROUPS[number // WORLDS_PER_GROUP]


def held_world(number):
    group = held_group(number)
    policies, support = partial_world(f"transport-480-{group}", number, shifted=False)
    rng = Random(f"rtm/480/regime/{number}")
    if group == "reversed":
        axis = rng.randrange(3)
        policies = (*policies[:2], *(reverse_effect(policies[kind], axis) for kind in TARGETS))
    elif group == "independent":
        policies = (*policies[:2], *(table(policies[kind][0], [rng.randrange(2) for _ in range(3)]) for kind in TARGETS))
    return policies, support


def fits(bits, observed):
    return all(bits[cell] == outcome for cell, outcome in observed.items())


def conditioned_families(learned, visible, origin, priors=PRIORS, reversals=REVERSALS):
    states = []
    independent = [[(bits, 1 / 8) for bits in compatible(visible[kind])] for kind in TARGETS]
    for family, axes in reversals.items():
        target_options = independent if axes is None else [[(reverse_effects(bits, axes), mass) for bits, mass in values]
                                                           for values in learned]
        first, second = [[(bits, mass) for bits, mass in options if fits(bits, visible[kind])]
                         for kind, options in zip(TARGETS, target_options, strict=True)]
        states.extend(((*origin, *a, *b), weight_a * weight_b * priors[family], family)
                      for (a, weight_a), (b, weight_b) in product(first, second))
    return states


def competing_states(history, visible, priors=PRIORS, reversals=REVERSALS):
    states = []
    for left, right in product(*(compatible(records) for records in visible[:2])):
        learned = [history.distribution(kind, left, right, visible[kind][0]) for kind in TARGETS]
        states.extend(conditioned_families(learned, visible, (*left, *right), priors, reversals))
    return states


def joint(states):
    return [(bits, mass) for bits, mass, _ in states]


def family_probabilities(states):
    masses = dict.fromkeys(GROUPS, 0.)
    for _, mass, family in states:
        masses["reversed" if family.startswith("reverse/") else family] += mass
    total = sum(masses.values())
    return {group: mass / total for group, mass in masses.items()}


def capture(tools, counts, history, memory, number):
    visible = [{} for _ in range(4)]
    records = []
    for kind, cell, malformed in sorted(held_world(number)[1]):
        marker = f"initial-{number}-{kind}-{cell}-{malformed}"
        outcome = execute(tools, counts, number, kind, cell, malformed, marker)
        records.append(observation(marker, kind, cell, malformed, outcome))
        if malformed:
            visible[kind][cell] = outcome
    witness = TARGETS[(number // 2) % 2]
    target = next(kind for kind in TARGETS if kind != witness)
    missing = [cell for cell in CELLS if cell not in visible[target]]
    points = [4 * target + cell for cell in missing]
    descriptors = [observation("query", target, cell, 1, 0).descriptor for cell in missing]
    source = source_candidates(visible)
    witness_actions = [4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))]
    rng = Random(f"rtm/480/approved/{number}")
    if number % 3 == 0:
        source.remove(rng.choice(source))
        witness_actions.remove(rng.choice(witness_actions))
    approved = sorted((*source, *witness_actions))
    assert not set(approved).intersection(points)
    states = competing_states(history, visible)
    base = [state for state in states if state[2] == "persistent"]
    values = prior_gain(joint(states), approved, points)
    regular = prior_gain(joint(base), approved, points)
    learned, learned_before = memory_gain(memory, records, descriptors, joint(states), approved)

    def select(actions, values):
        return max(actions, key=lambda point: (round(values[point], 9), -point))

    selection = {"competing": select(approved, values), "source": select(source, values),
                 "witness": select(witness_actions, values), "persistent": select(approved, regular),
                 "memory": select(approved, learned)}
    metadata = {"world": number, "initialRecords": [obs.__dict__ for obs in records], "target": target, "witness": witness,
                "points": points, "approved": approved, "selected": selection, "initialFamilies": family_probabilities(states),
                "initialForecast": predict(joint(states), points), "nativeBefore": learned_before,
                "value": {"competing": list(values.items()), "persistent": list(regular.items()), "memory": list(learned.items())}}
    return metadata, records, descriptors, states


def read_results(tools, counts, memory, plan, records, descriptors, states):
    number = plan["world"]
    points = plan["points"]
    forecasts = {}
    for method, point in plan["selected"].items():
        assert point in plan["approved"] and point not in points
        kind, cell = divmod(point, 4)
        marker = f"probe-{number}-{method}"
        outcome = execute(tools, counts, number, kind, cell, 1, marker)
        posterior = [item for item in states if item[0][point] == outcome]
        result = {"observed": outcome, "families": family_probabilities(posterior), "forecast": predict(joint(posterior), points)}
        if method == "competing":
            persist = [item for item in posterior if item[2] == "persistent"]
            result["persistMatched"] = predict(joint(persist), points)
            receipt = observation(marker, kind, cell, 1, outcome)
            memory.replace_observations(records)
            memory.observe(receipt)
            saved = memory._state_relations.clone()
            result["nativeMatched"] = memory.predict(descriptors)
            memory.correct(replace(receipt, rejected=1 - outcome))
            alternate = [item for item in states if item[0][point] == 1 - outcome]
            result["familyChangedOnCorrection"] = family_probabilities(alternate) != result["families"]
            result["memoryChangedOnCorrection"] = memory.predict(descriptors) != result["nativeMatched"]
            rechecked = execute(tools, counts, number, kind, cell, 1, f"recheck-{number}")
            assert rechecked == outcome
            memory.correct(replace(receipt, rejected=rechecked))
            restored = [item for item in states if item[0][point] == rechecked]
            assert family_probabilities(restored) == result["families"] and predict(joint(restored), points) == result["forecast"]
            assert torch.equal(memory._state_relations, saved) and memory.predict(descriptors) == result["nativeMatched"]
        forecasts[method] = result
    return {**plan, "results": forecasts}


def losses(row):
    arms = {method: result["forecast"] for method, result in row["results"].items()}
    candidate = row["results"]["competing"]
    arms.update(no_read=row["initialForecast"], persistent_matched=candidate["persistMatched"], native_matched=candidate["nativeMatched"])
    scores = {name: mean((p - label) ** 2 for p, label in zip(values, row["labels"], strict=True)) for name, values in arms.items()}
    before = mean((p - (group == row["group"])) ** 2 for group, p in row["initialFamilies"].items())
    after = mean((p - (group == row["group"])) ** 2 for group, p in candidate["families"].items())
    return scores, before, after


def summarize(rows):
    cohorts = defaultdict(list)
    for row in rows:
        info = losses(row)
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for group in ("all", row["group"], transport, f"target/{row['target']}"):
            cohorts[group].append(info)
    scores = {group: {name: mean(case[0][name] for case in cases) for name in cases[0][0]} for group, cases in cohorts.items()}
    families = {group: {"before": mean(case[1] for case in cases), "after": mean(case[2] for case in cases)}
                for group, cases in cohorts.items()}
    intervals = {name: confidence_interval([case[0][name] - case[0]["competing"] for case in cohorts["all"]]) for name in CONTROLS}
    baseline = scores["all"]
    gates = {"sameBudgetGain": all(baseline[name] - baseline["competing"] >= .01 for name in CONTROLS),
             "groupBound": all(values["competing"] - values[name] <= .005 for group, values in scores.items()
                               if group != "all" for name in CONTROLS),
             "pairedInterval": all(interval[0] > 0 for interval in intervals.values()),
             "sameEvidenceGain": baseline["persistent_matched"] - baseline["competing"] >= .01}
    return scores, families, intervals, gates


def evaluate(weights, release):
    torch.set_num_threads(1)
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    memory = models["pairs"]
    history = HistoricalPolicies([partial_world("development", i) for i in range(DEVELOPMENT)])
    counts = Counter()
    with http_tool(partial(transport_label, scenario=held_world), published=API, endpoint=ROUTE) as http, mcp_tool(__file__) as mcp:
        tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
        plans = [capture(tools, counts, history, memory, number) for number in range(WORLDS_PER_GROUP * len(GROUPS))]
        decisions = seal([plan for plan, *_ in plans])
        rows = [read_results(tools, counts, memory, *plan) for plan in plans]
        forecast = seal(rows)
        for row in rows:
            number = row["world"]
            row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}") for point in row["points"]]
            row["group"] = held_group(number)
    scores, families, intervals, gates = summarize(rows)
    return {"run": 480, "releaseCommit": release, "frozenWeightSha256": training["weightSha256"]["pairs"], "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "actualCalls": counts, "decisionCommitment": decisions,
            "forecastCommitment": forecast, "actualCallsPerMethod": len(rows), "independentRechecks": len(rows),
            "scores": scores, "familyScores": families, "pairedIntervals": intervals, "gates": gates,
            "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio"]:
        stdio(partial(transport_label, scenario=held_world), name="Competing relation probe")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.weights, args.release_commit), separators=(",", ":"), sort_keys=True))

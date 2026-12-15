"""Compare neural and empirical priors under the same competing tool hypotheses."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_competing_relation_probes import fits, joint, reverse_effect
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_discovered_learned_memory import PROFILES, policy_source
from rtm_learned_source_acquisition import (
    HistoricalPolicies,
    observation,
    prior_gain,
    seal,
)
from rtm_partial_source_transfer import ARCHITECTURES, compatible, partial_world
from rtm_source_reading_plan import confidence_interval, predict
from rtm_sparse_policy_transfer import (
    CELLS,
    DEVELOPMENT,
    TARGETS,
    actual,
    restore_training,
    table,
)
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

from rtm_model.memory import CAPABILITIES

FROZEN = "a063cc6582d46b9e8193585daefe3be16e67c791"
WORLDS_PER_GROUP = 48
GROUPS = ("persistent", "single", "double", "independent")
CONTROLS = ("events", "direct", "native")
MASSES = (.4, .3, .075, .025)


def shifted(bits, axes):
    for axis in axes:
        bits = reverse_effect(bits, axis)
    return bits


def held_group(number):
    return GROUPS[number // WORLDS_PER_GROUP]


def held_world(number):
    group = held_group(number)
    policies, support = partial_world(f"transport-481-{group}", number, shifted=False)
    rng = Random(f"rtm/481/latent-family/{number}")
    if group in ("single", "double"):
        axes = rng.sample(range(3), GROUPS.index(group))
        policies = (*policies[:2], *(shifted(policies[kind], axes) for kind in TARGETS))
    elif group == "independent":
        policies = (*policies[:2], *(table(policies[kind][0], [rng.randrange(2) for _ in range(3)]) for kind in TARGETS))
    return policies, support


def resolve(world, kind, profile, malformed, marker):
    with closing(policy_source()) as source:
        return actual(source, held_world(world)[0], kind, PROFILES.index(profile), malformed, marker)


def branches(nominal, visible, origin):
    states = []
    for changes, total in enumerate(MASSES):
        options = list(combinations(range(3), changes))
        for axes in options:
            policies = [[(variant, mass) for bits, mass in possibilities if fits(variant := shifted(bits, axes), visible[kind])]
                        for kind, possibilities in zip(TARGETS, nominal, strict=True)]
            states.extend(((*origin, *a, *b), total / len(options) * weight_a * weight_b, f"change/{changes}")
                          for (a, weight_a), (b, weight_b) in product(*policies))
    independent = [compatible(visible[kind]) for kind in TARGETS]
    states.extend(((*origin, *a, *b), .2 / 64, "independent") for a, b in product(*independent))
    return states


def direct_states(history, visible):
    states = []
    for left, right in product(*(compatible(records) for records in visible[:2])):
        nominal = [history.distribution(kind, left, right, visible[kind][0]) for kind in TARGETS]
        states.extend(branches(nominal, visible, (*left, *right)))
    return states


def primary_evidence(records):
    return [record for record in records if record.descriptor[:CAPABILITIES].index(1) not in TARGETS
            or record.descriptor[CAPABILITIES:CAPABILITIES + 2] == (0, 0)]


def neural_nominal(memory, records, visible):
    memory.replace_observations(primary_evidence(records))
    guarded, predictions = memory.policy_posteriors()
    assert all(guarded[kind] == {0: visible[kind][0]} for kind in TARGETS)
    nominal = [list(zip(tables.int().tolist(), probabilities.tolist(), strict=True))
               for tables, probabilities in (predictions[kind] for kind in TARGETS)]
    assert all(abs(sum(mass for _, mass in alternatives) - 1) < 1e-6 for alternatives in nominal)
    return nominal


def neural_states(memory, records, visible):
    return branches(neural_nominal(memory, records, visible), visible, (None,) * 8)


def family_probabilities(states):
    masses = dict.fromkeys(("change/0", "change/1", "change/2", "change/3", "independent"), 0.)
    for _, mass, family in states:
        masses[family] += mass
    total = sum(masses.values())
    return {key: mass / total for key, mass in masses.items()}


def observe_probe(states, point, outcome, queries):
    conditional = [state for state in states if state[0][point] == outcome]
    return {"forecast": predict(joint(conditional), queries), "families": family_probabilities(conditional)}


def capture(tools, counts, history, models, number):
    visible = [{} for _ in range(4)]
    records = []
    for kind, cell, malformed in sorted(held_world(number)[1]):
        marker = f"initial-{number}-{kind}-{cell}-{malformed}"
        value = execute(tools, counts, number, kind, cell, malformed, marker)
        records.append(observation(marker, kind, cell, malformed, value))
        if malformed:
            visible[kind][cell] = value
    witness = TARGETS[(number // 2) % 2]
    target = next(kind for kind in TARGETS if kind != witness)
    missing = [cell for cell in CELLS if cell not in visible[target]]
    queries = [4 * target + cell for cell in missing]
    descriptors = [observation("query", target, cell, 1, 0).descriptor for cell in missing]
    approved = [4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))]
    if number % 3 == 0:
        approved.remove(Random(f"rtm/481/approved/{number}").choice(approved))
    states = {"direct": direct_states(history, visible)}
    states.update({name: neural_states(memory, records, visible) for name, memory in models.items()})
    values = prior_gain(joint(states["direct"]), approved, queries)
    selected = max(approved, key=lambda point: (round(values[point], 9), -point))
    plan = {"world": number, "target": target, "witness": witness, "approved": approved, "selected": selected,
            "initialRecords": [record.__dict__ for record in records], "queries": queries, "values": list(values.items()),
            "initialForecasts": {name: predict(joint(choices), queries) for name, choices in states.items()},
            "initialFamilies": {name: family_probabilities(choices) for name, choices in states.items()}}
    return plan, records, descriptors, states


def read_probe(tools, counts, memory, plan, records, descriptors, states):
    number = plan["world"]
    point = plan["selected"]
    assert point in plan["approved"] and point not in plan["queries"]
    kind, cell = divmod(point, 4)
    marker = f"actual-probe-{number}"
    outcome = execute(tools, counts, number, kind, cell, 1, marker)
    forecasts = {name: observe_probe(choices, point, outcome, plan["queries"]) for name, choices in states.items()}
    receipt = observation(marker, kind, cell, 1, outcome)
    memory.replace_observations(records)
    memory.observe(receipt)
    native = memory.predict(descriptors)
    initial = memory._state_relations.clone()
    memory.correct(replace(receipt, rejected=1 - outcome))
    wrong = observe_probe(states["pairs"], point, 1 - outcome, plan["queries"])
    changed_memory = memory.predict(descriptors) != native
    rechecked = execute(tools, counts, number, kind, cell, 1, f"recheck-{number}")
    assert rechecked == outcome
    memory.correct(replace(receipt, rejected=rechecked))
    assert observe_probe(states["pairs"], point, rechecked, plan["queries"]) == forecasts["pairs"]
    assert memory.predict(descriptors) == native and torch.equal(memory._state_relations, initial)
    return {**plan, "observed": outcome, "forecasts": forecasts, "native": native, "nativeChangedOnCorrection": changed_memory,
            "mixtureChangedOnCorrection": wrong != forecasts["pairs"]}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        probabilities = {name: forecast["forecast"] for name, forecast in row["forecasts"].items()}
        probabilities["native"] = row["native"]
        error = {name: mean((p - y) ** 2 for p, y in zip(values, row["labels"], strict=True)) for name, values in probabilities.items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for group in ("all", row["group"], transport, f"target/{row['target']}"):
            groups[group].append(error)
    scores = {group: {name: mean(case[name] for case in cases) for name in cases[0]} for group, cases in groups.items()}
    intervals = {name: confidence_interval([case[name] - case["pairs"] for case in groups["all"]]) for name in CONTROLS}
    gates = {"sameEvidenceGain": all(scores["all"][name] - scores["all"]["pairs"] >= .01 for name in CONTROLS),
             "groupBound": all(values["pairs"] - values[name] <= .005 for group, values in scores.items()
                               if group != "all" for name in CONTROLS),
             "pairedInterval": all(interval[0] > 0 for interval in intervals.values())}
    return scores, intervals, gates


def evaluate(weights, release):
    torch.set_num_threads(1)
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    counts = Counter()
    with http_tool(resolve, published=API, endpoint=ROUTE) as http, mcp_tool(__file__) as mcp:
        tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
        plans = [capture(tools, counts, history, models, number) for number in range(WORLDS_PER_GROUP * len(GROUPS))]
        decisions = seal([plan for plan, *_ in plans])
        rows = [read_probe(tools, counts, models["pairs"], *plan) for plan in plans]
        forecasts = seal(rows)
        for row in rows:
            number = row["world"]
            row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}") for point in row["queries"]]
            row["group"] = held_group(number)
    scores, intervals, gates = summarize(rows)
    return {"run": 481, "releaseCommit": release, "weightSha256": training["weightSha256"], "heldWorlds": len(rows),
            "decisionCommitment": decisions, "forecastCommitment": forecasts, "actualCalls": counts,
            "heldRequests": sum(len(row["labels"]) for row in rows), "sharedInterventions": len(rows), "correctionRechecks": len(rows),
            "scores": scores, "pairedIntervals": intervals, "gates": gates, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio"]:
        stdio(resolve, name="Learned competing relation readout")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.weights, args.release_commit), separators=(",", ":"), sort_keys=True))

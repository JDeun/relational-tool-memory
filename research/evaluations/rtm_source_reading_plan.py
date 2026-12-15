"""Compare one-read source acquisition policies on untouched native-tool worlds."""

import json
from contextlib import closing
from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean

from rtm_discovered_learned_memory import policy_source
from rtm_partial_source_information import marginal_counts, posterior, value_of_reading
from rtm_partial_source_transfer import partial_world
from rtm_sparse_policy_transfer import CELLS, TARGETS, actual

HELD_PER_GROUP = 96
CONTROLS = ("uniform", "fewest_observed")
ARMS = ("no_read", "value", *CONTROLS)


def mixed_posterior(visible):
    stable = posterior(visible, shifted=False)
    shifted = posterior(visible, shifted=True)
    # Put both prior components on the same denominator before conditioning.
    states = []
    for (bits, mass), (alternate, shifted_mass) in zip(stable, shifted, strict=True):
        assert bits == alternate
        states.append((bits, mass + (200 // 4) ** 6 * shifted_mass))
    return states


def source_candidates(visible):
    return [4 * tool + cell for tool in (0, 1) for cell in CELLS if cell not in visible[tool]
            and any((cell ^ known).bit_count() == 1 for known in visible[tool])]


def choose(states, visible, points, seed):
    actions = source_candidates(visible)
    counts = marginal_counts(states, set(points).union(actions))
    total = sum(mass for _, mass in states)
    values = {action: value_of_reading(states, points, action, counts, total) for action in actions}
    return {"value": max(actions, key=lambda action: (values[action], -action)),
            "uniform": Random(seed).choice(actions),
            "fewest_observed": min(actions, key=lambda action: (len(visible[action // 4]), action))}, values


def predict(states, points):
    counts = marginal_counts(states, points)
    total = sum(mass for _, mass in states)
    return [counts[point] / total for point in points]


def capture(db, index, group):
    policies, support = partial_world(f"value-477-{group}", index, shifted=group == "shifted")
    tag = f"{group}-{index}"
    visible = [{cell: actual(db, policies, tool, cell, 1, f"{tag}-initial-{tool}-{cell}")
                for cell in CELLS if (tool, cell, 1) in support} for tool in range(4)]
    points = [4 * tool + cell for tool in TARGETS for cell in CELLS if cell not in visible[tool]]
    states = mixed_posterior(visible)
    choices, values = choose(states, visible, points, f"rtm/477/uniform/{tag}")
    probabilities = {"no_read": predict(states, points)}
    observations = {}
    for method, point in choices.items():
        tool, cell = divmod(point, 4)
        result = actual(db, policies, tool, cell, 1, f"{tag}-{method}-{tool}-{cell}")
        conditioned = [(bits, mass) for bits, mass in states if bits[point] == result]
        probabilities[method] = predict(conditioned, points)
        observations[method] = {"input": [tool, cell], "rejected": result, "estimatedValue": float(values[point])}
    return {"world": index, "group": group, "initial": [list(records.items()) for records in visible],
            "queries": [divmod(point, 4) for point in points], "additionalReadings": observations,
            "probabilities": probabilities}, policies


def confidence_interval(differences):
    rng = Random(477)
    replicates = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(4000))
    return [replicates[100], replicates[3900]]


def evaluate():
    groups = ("stable", "shifted")
    with closing(policy_source()) as db:
        captured = [capture(db, index, group) for group, index in product(groups, range(HELD_PER_GROUP))]
        rows = [row for row, _ in captured]
        commitment = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        for row, policies in captured:
            tag = f"{row['group']}-{row['world']}"
            row["labels"] = [actual(db, policies, tool, cell, 1, f"{tag}-held-{tool}-{cell}") for tool, cell in row["queries"]]
            row["brier"] = {name: mean((p - y) ** 2 for p, y in zip(values, row["labels"], strict=True))
                            for name, values in row["probabilities"].items()}
    cohorts = {"all": rows, **{group: [row for row in rows if row["group"] == group] for group in groups}}
    scores = {group: {arm: mean(row["brier"][arm] for row in members) for arm in ARMS}
              for group, members in cohorts.items()}
    gains = {name: scores["all"][name] - scores["all"]["value"] for name in ARMS if name != "value"}
    intervals = {name: confidence_interval([row["brier"][name] - row["brier"]["value"] for row in rows])
                 for name in CONTROLS}
    gates = {"sameBudgetGain": all(gains[name] >= .01 for name in CONTROLS),
             "groupBound": all(scores[group]["value"] - scores[group][name] <= .005 for group, name in product(groups, CONTROLS)),
             "pairedInterval": all(intervals[name][0] > 0 for name in CONTROLS)}
    return {"run": 477, "heldWorlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "initialExecutions": sum(sum(map(len, row["initial"])) for row in rows),
            "additionalExecutions": {name: sum(name in row["additionalReadings"] for row in rows) for name in ("value", *CONTROLS)},
            "forecastCommitment": commitment, "scores": scores, "gains": gains, "pairedIntervals": intervals,
            "gates": gates, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))

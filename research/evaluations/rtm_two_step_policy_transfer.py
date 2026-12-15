"""Compare two adaptive, single-coordinate probes with one fixed terminal reader."""

import argparse
import json
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean

from rtm_active_policy_transfer import CELLS, WORKLOADS, distribution
from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import descriptor, native_result
from rtm_policy_workload import expected_brier_gain
from rtm_sparse_policy_transfer import (
    DEVELOPMENT,
    HELD_PER_GROUP,
    TARGETS,
    RuleControls,
    world,
)

ARMS = ("split", "greedy", "lookahead")
BUDGET = 2
TARGET_NAMES = {2: "hex", 3: "ascii"}


def next_cells(approved, visited):
    return tuple(i for i in approved if i not in visited and any((i ^ j).bit_count() == 1 for j in visited))


def condition(policies, observed):
    remaining = [(bits, mass) for bits, mass in policies if all(bits[i] == label for i, label in observed.items())]
    assert remaining
    outcomes, masses = zip(*remaining, strict=True)
    return distribution(outcomes, masses)


def terminal_risk(policies, demand):
    predicted = (sum(mass * bits[i] for bits, mass in policies) for i in CELLS)
    return sum(weight * p * (1 - p) for weight, p in zip(demand, predicted, strict=True))


def projected_loss(policies, approved, visited, demand, action, remaining):
    loss = 0
    for outcome in (0, 1):
        subset = [(bits, mass) for bits, mass in policies if bits[action] == outcome]
        chance = sum(mass for _, mass in subset)
        if chance:
            posterior = [(bits, mass / chance) for bits, mass in subset]
            actions = next_cells(approved, visited | {action}) if remaining > 1 else ()
            if actions:
                branch = min(projected_loss(posterior, approved, visited | {action}, demand, point, remaining - 1)
                             for point in actions)
            else:
                branch = terminal_risk(posterior, demand)
            loss += chance * branch
    return loss


def verify_adaptive_loss():
    shapes = ((0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 0, 0), (0, 1, 1, 0))
    demand = (Fraction(1, 6), Fraction(1, 3), Fraction(1, 2))
    cases = 0
    for mask, approved in product(range(1, 16), ((1, 2), (1, 3), (2, 3), CELLS)):
        selected = [bits for i, bits in enumerate(shapes) if mask & (1 << i)]
        policies = distribution(selected, [Fraction(i + 1) for i in range(len(selected))])
        for first in next_cells(approved, {0}):
            legal = next_cells(approved, {0, first})
            alternatives = []
            for second in product(legal, repeat=2):
                risk = 0
                for left, right in product((0, 1), repeat=2):
                    matching = [(bits, mass) for bits, mass in policies if bits[first] == left and bits[second[left]] == right]
                    total = sum(weight for _, weight in matching)
                    if total:
                        risk += total * terminal_risk([(bits, weight / total) for bits, weight in matching], demand)
                alternatives.append(risk)
            assert projected_loss(policies, approved, {0}, demand, first, BUDGET) == min(alternatives)
            cases += 1
    return cases


def choose(arm, policies, approved, observed, demand, remaining):
    visited = set(observed)
    actions = next_cells(approved, visited)
    if arm == "split":
        def key(action):
            positives = sum(bits[action] for bits, _ in policies)
            marginal = sum(mass * bits[action] for bits, mass in policies)
            return max(positives, len(policies) - positives), round(abs(marginal - .5), 12), action
    elif arm == "greedy":
        def key(action):
            return -round(expected_brier_gain(policies, action, (0, *demand)), 12), action
    else:
        def key(action):
            return round(projected_loss(policies, approved, visited, demand, action, remaining), 12), action
    return min(actions, key=key)


def execute(db, policies, kind, cell, malformed, marker):
    a, b = measures(db, PROFILES[cell])
    assert cell == a + 2 * b
    return int(native_result(descriptor(kind, a, b, malformed), bool(policies[kind][cell]), marker, target=True))


def captured_sources(db, policies, label):
    return tuple(tuple(execute(db, policies, kind, cell, 1, f"{label}-seed-{kind}-{cell}") for cell in range(4))
                 for kind in (0, 1))


def collect(db, rules, policies, index, group, kind, sources):
    marker = f"{group}-{index}-{kind}"
    rng = Random(f"rtm/473/queries/{marker}")
    excluded = rng.choice((None, None, 1, 2, 3))
    approved = tuple(cell for cell in CELLS if cell != excluded)
    demand = rng.choice(WORKLOADS)
    anchor = execute(db, policies, kind, 0, 1, f"{marker}-target-anchor")
    outcomes, _, mass = rules.policy_weights(kind, sources, {0: anchor})
    prior = distribution(outcomes, mass)
    arms = {}
    for arm in ARMS:
        observed = {0: anchor}
        for step in range(BUDGET):
            detail = condition(prior, observed)
            point = choose(arm, detail, approved, observed, demand, BUDGET - step)
            assert point in next_cells(approved, observed)
            observed[point] = execute(db, policies, kind, point, 1, f"{marker}-{arm}-{step}")
        probabilities = [rules.forecast(kind, sources, observed, cell)[2] for cell in CELLS]
        arms[arm] = {"actions": list(observed.items())[1:], "probabilities": probabilities}
    return {"world": index, "group": group, "target": kind, "sources": sources, "anchor": anchor,
            "approved": approved, "demand": demand, "arms": arms}


def evaluate(db, rules):
    pending = []
    for group, index in product(("stable", "shifted"), range(HELD_PER_GROUP)):
        policies, _ = world(f"two-step-473-{group}", index, shifted=group == "shifted")
        sources = captured_sources(db, policies, f"{group}-{index}")
        pending.extend((collect(db, rules, policies, index, group, kind, sources), policies) for kind in TARGETS)
    rows = [row for row, _ in pending]
    commitment = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    for row, policies in pending:
        key = f"{row['group']}-{row['world']}-{row['target']}-held"
        row["labels"] = [execute(db, policies, row["target"], cell, 1, f"{key}-{cell}") for cell in CELLS]
    return rows, commitment


def weighted_loss(probabilities, labels, demand):
    return sum(w * (p - y) ** 2 for w, p, y in zip(demand, probabilities, labels, strict=True))


def oracle_loss(row, rules):
    labels, demand = row["labels"], row["demand"]
    approved = row["approved"]
    candidates = []
    for first in next_cells(approved, {0}):
        for second in next_cells(approved, {0, first}):
            observed = {0: row["anchor"], first: labels[first - 1], second: labels[second - 1]}
            estimates = [rules.forecast(row["target"], row["sources"], observed, point)[2] for point in CELLS]
            candidates.append(weighted_loss(estimates, labels, demand))
    return min(candidates)


def summarize(rows, rules):
    groups = {"all": rows}
    groups.update({group: [row for row in rows if row["group"] == group] for group in ("stable", "shifted")})
    groups.update({name: [row for row in rows if row["target"] == kind] for kind, name in TARGET_NAMES.items()})
    summary = {}
    for key, cohort in groups.items():
        summary[key] = {}
        for arm in ARMS:
            scores = [weighted_loss(row["arms"][arm]["probabilities"], row["labels"], row["demand"]) for row in cohort]
            joints = [(row["arms"][arm]["probabilities"][-1] - row["labels"][-1]) ** 2 for row in cohort]
            joint_checks = sum(any(action == 3 for action, _ in row["arms"][arm]["actions"]) for row in cohort)
            summary[key][arm] = {"weighted": mean(scores), "joint": mean(joints), "jointInterventions": joint_checks}
    pooled = summary["all"]
    oracle = mean(oracle_loss(row, rules) for row in rows)
    assert all(oracle <= arm["weighted"] + 1e-12 for arm in pooled.values())
    candidates = ("split", "greedy")
    gates = {"pooledGain": all(pooled[arm]["weighted"] - pooled["lookahead"]["weighted"] >= .01 for arm in candidates),
             "groupRegressionBound": all(summary[group]["lookahead"]["weighted"] - summary[group][arm]["weighted"] <= .015
                                         for group, arm in product(("stable", "shifted", *TARGET_NAMES.values()), candidates)),
             "jointForecastBound": all(pooled["lookahead"]["joint"] - pooled[arm]["joint"] <= .005 for arm in candidates)}
    return summary, oracle, gates


def run(commit):
    rules = RuleControls([world("development", index) for index in range(DEVELOPMENT)])
    with closing(policy_source()) as db:
        rows, commitment = evaluate(db, rules)
    scores, oracle, gates = summarize(rows, rules)
    return {"run": 473, "releaseCommit": commit, "forecastCommitment": commitment, "rows": rows,
            "heldRequests": sum(len(row["labels"]) for row in rows), "interventionsPerArm": BUDGET * len(rows),
            "adaptiveLossCases": verify_adaptive_loss(),
            "gates": gates, "accepted": all(gates.values()), "scores": scores,
            "oracleTerminalLoss": oracle, "oracleGreedyHeadroom": scores["all"]["greedy"]["weighted"] - oracle,
            "firstActionChangesFromGreedy": sum(row["arms"]["greedy"]["actions"][0][0] != row["arms"]["lookahead"]["actions"][0][0]
                                               for row in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-commit", required=True)
    print(json.dumps(run(parser.parse_args().release_commit), indent=2, sort_keys=True))

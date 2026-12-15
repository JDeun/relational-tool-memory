"""Audit the exact information in acquired measurements and tool executions."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from rtm_competing_relation_probes import joint, reverse_effects
from rtm_composed_measurement_relations import EXPANDED
from rtm_evidence_conditioned_transfer import CONTROLS, robust_plan
from rtm_learned_source_acquisition import seal
from rtm_measured_relation_followup import METERS, PATTERNS, Planning
from rtm_partial_source_information import marginal_counts, posterior
from rtm_sparse_policy_transfer import TARGETS

FAMILY_COUNTS = {"persistent": 48, "independent": 64,
                 **{name: (32 if len(axes) == 3 else 16) for name, axes in EXPANDED.items() if axes}}


def measured_patterns(axes):
    members = [tuple(int(index in axes) for index in range(3))] * 8 if axes is not None else tuple(product((0, 1), repeat=3))
    return Counter((display, a, b, (a + b + j) % 2, int(axes is not None))
                   for (a, b, j), display in product(members, (0, 1)))


PHYSICAL_METERS = {family: measured_patterns(axes) for family, axes in EXPANDED.items()}


def actual_prefix(records):
    visible = [{} for _ in range(4)]
    for record in records:
        *roles, a, b, malformed = record["descriptor"]
        if malformed:
            visible[roles.index(1)][a + 2 * b] = record["rejected"]
    return visible


def physical_states(records):
    visible = actual_prefix(records)
    anchors = [points if kind not in TARGETS else {0: points[0]} for kind, points in enumerate(visible)]
    states = []
    for bits, weight in posterior(anchors, shifted=False):
        for family, axes in EXPANDED.items():
            if axes is None:
                variant = bits
                mass = FAMILY_COUNTS[family] * (200 ** 6 // 64)
            else:
                variant = (*bits[:8], *reverse_effects(bits[8:12], axes), *reverse_effects(bits[12:], axes)) if axes else bits
                mass = FAMILY_COUNTS[family] * weight
            if all(variant[4 * kind + cell] == value for kind in TARGETS for cell, value in visible[kind].items()):
                states.append((variant, mass, family))
    return states


def condition(states, evidence):
    probes = {action: value for action, value in evidence if isinstance(action, int)}
    readings = [(METERS.index(action), value) for action, value in evidence if isinstance(action, str)]
    evidence_weights = {family: sum(count for vector, count in patterns.items() if all(vector[index] == value for index, value in readings))
                        for family, patterns in PHYSICAL_METERS.items()}
    return [(bits, mass * evidence_weights[family], family) for bits, mass, family in states
            if evidence_weights[family] and all(bits[point] == value for point, value in probes.items())]


def risk(states, queries):
    mass = sum(weight for _, weight, _ in states)
    counts = marginal_counts(joint(states), queries)
    return Fraction(sum(value * (mass - value) for value in counts.values()), len(queries) * mass ** 2)


def risk_after_action(states, observed, action, queries):
    branches = [condition(states, (*observed, (action, value))) for value in (0, 1)]
    masses = [sum(weight for _, weight, _ in branch) for branch in branches]
    return sum(Fraction(weight, sum(masses)) * risk(branch, queries) for branch, weight in zip(branches, masses, strict=True) if weight)


def inspect(row):
    number = row["world"]
    states = physical_states(row["initial"])
    first, second = row["first"]["robust"], row["afterFirst"]["robust"]["following"]
    early = ((first, row["afterFirst"]["robust"]["value"]),)
    admitted = (*early, (second, row["afterSecond"]["robust"]))
    queries = row["queries"]
    after_first = condition(states, early)
    final = condition(states, admitted)
    total = sum(mass for _, mass, _ in final)
    before_second_risk = risk(after_first, queries)
    options = [action for action in row["allowed"] if action != first]
    possibilities = {action: risk_after_action(states, early, action, queries) for action in options}
    counts = marginal_counts(joint(final), queries)
    q = [value / total for value in counts.values()]
    regrets = {name: mean((p - expected) ** 2 for p, expected in zip(row["forecasts"][name], q, strict=True))
               for name in ("robust", "matched_direct", "pairs", "events", "conditional_adapter", "fixed_adapter")}
    detach = [state for state in final if state[2] == "independent"]
    linked = [state for state in final if state[2] != "independent"]
    risk_known = sum(Fraction(sum(mass for _, mass, _ in branch), total) * risk(branch, queries) for branch in (detach, linked) if branch)
    terminal = risk(final, queries)
    expected = before_second_risk - possibilities[second]
    maximum = before_second_risk - min(possibilities.values())
    assert 0 <= expected <= maximum and risk_known <= terminal
    return {"world": number, "expectedRecordedSecondGain": float(expected), "expectedOptimalSecondGain": float(maximum),
            "conditionalBayesBrier": float(terminal), "perfectDetachmentSignalGain": float(terminal - risk_known), "regret": regrets}


def verify_minimax():
    actions = (3, 7, "queue_trace", "route_binding")
    queries = (4, 8)

    def label(state, action):
        bits, pattern, _ = state
        return bits[action] if isinstance(action, int) else pattern[METERS.index(action)]

    def probability(states):
        total = sum(mass for _, _, mass in states)
        return [sum(mass * bits[point] for bits, _, mass in states) / total for point in queries], total

    for case in range(24):
        rng = Random(case + 490)
        points = [tuple(rng.randrange(2) for _ in range(16)) for _ in range(6)]
        families = ["alpha", "beta"] * 3
        tables = {name: [rng.randrange(1, 6) for _ in PATTERNS] for name in sorted(set(families))}
        exact = {name: [Fraction(count, sum(weights)) for count in weights] for name, weights in tables.items()}
        compact = [[(bits, rng.randrange(1, 6), family) for bits, family in zip(points, families, strict=True)] for _ in range(2)]
        expanded = [[(bits, pattern, mass * p) for bits, mass, family in states for pattern, p in zip(PATTERNS, exact[family], strict=True)]
                    for states in compact]
        totals = [sum(weight for _, _, weight in states) for states in expanded]
        options = {}
        oracles = [Fraction(1), Fraction(1)]
        for first in actions:
            continuing = tuple(action for action in actions if action != first)
            for children in product(continuing, repeat=2):
                robust, own = [Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]
                for no, yes in product((0, 1), repeat=2):
                    branches = [[state for state in states if label(state, first) == no and label(state, children[no]) == yes]
                                for states in expanded]
                    if not branches[0]:
                        assert not branches[1]
                        continue
                    probabilities, mass = zip(*(probability(branch) for branch in branches), strict=True)
                    mean_prediction = [(p + q) / 2 for p, q in zip(*probabilities, strict=True)]
                    for k in range(2):
                        q = probabilities[k]
                        own[k] += mass[k] / totals[k] * sum(p * (1 - p) for p in q) / len(queries)
                        robust[k] += mass[k] / totals[k] * sum(p * (1 - p) + (x - p) ** 2 for p, x in zip(q, mean_prediction, strict=True)) / len(queries)
                options[first, children] = robust
                oracles = [min(prior, loss) for prior, loss in zip(oracles, own, strict=True)]
        score = {key: max(value - optimum for value, optimum in zip(loss, oracles, strict=True)) for key, loss in options.items()}
        planner = Planning({name: list(map(float, weights)) for name, weights in exact.items()}, queries)
        first, following, regret = robust_plan(planner, compact, actions)
        assert abs(float(min(score.values())) - max(regret)) < 1e-12
        assert abs(float(score[first, following]) - max(regret)) < 1e-12
    return 24


def audit(report):
    assert report["run"] == 489
    visible = [{key: value for key, value in row.items() if key not in ("group", "parser", "labels")} for row in report["rows"]]
    terminal = {"afterSecond", "forecasts", "changedOnCorrection", "evidenceClass"}
    for name, reject in (("decisionCommitment", terminal | {"afterFirst"}), ("followupCommitment", terminal), ("forecastCommitment", set())):
        assert seal([{key: value for key, value in row.items() if key not in reject} for row in visible]) == report[name]
    calls = Counter()
    for row in visible:
        assert set(row["first"]) == {"robust", *CONTROLS}
        for name, first in row["first"].items():
            second = row["afterFirst"][name]["following"]
            assert first != second and {first, second} <= set(row["allowed"]) and not {first, second}.intersection(row["queries"])
            if name == "robust":
                assert second == row["robustContinuation"][row["afterFirst"][name]["value"]]
            elif name == "frozen_meter":
                assert first in row["approvedMeters"] and second in row["approvedMeters"]
            calls["meter" if isinstance(first, str) else "native"] += 1
            calls["meter" if isinstance(second, str) else "native"] += 1 + (name == "robust")
    assert calls == report["prospectiveCalls"] and report["independentRechecks"] == len(visible)
    results = [inspect(row) for row in visible]
    summary = {key: mean(row[key] for row in results) for key in results[0] if key not in ("world", "regret")}
    return {"run": 490, "sourceRun": 489, "worlds": len(results), "minimaxCases": verify_minimax(), "summary": summary,
            "forecastRegret": {arm: mean(row["regret"][arm] for row in results) for arm in results[0]["regret"]}, "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text())), sort_keys=True, indent=2))

"""Audit the fixed-family Bayes limit and the value of another approved reading."""

import argparse
import json
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

from rtm_discovered_learned_memory import policy_source
from rtm_partial_source_transfer import DIRECT, partial_world
from rtm_sparse_policy_transfer import CELLS, TARGETS, actual

EFFECTS = tuple(product((0, 1), repeat=3))


def outcome(anchor, terms, cell):
    a, b = cell & 1, cell >> 1
    return anchor ^ (a & terms[0]) ^ (b & terms[1]) ^ (a & b & terms[2])


def compatible_terms(visible):
    return [terms for terms in EFFECTS if all(outcome(visible[0], terms, cell) == label for cell, label in visible.items())]


def posterior(visible, shifted):
    rate_match, rate_flip = (3, 1) if shifted else (183, 17)
    distributions = [compatible_terms(records) for records in visible]
    states = []
    for origin in product(*distributions[:2]):
        target_weights = []
        for tool in TARGETS:
            anchor = visible[tool][0]
            compatible_anchors = [i for i in (0, 1) if visible[i][0] == anchor]
            preferred = compatible_anchors[0] if len(compatible_anchors) == 1 else tool - 2
            borrowed = (*origin[preferred][:2], origin[1 - preferred][2])
            target_weights.append([(terms, (rate_match ** n) * (rate_flip ** (3 - n))) for terms in distributions[tool]
                                   for n in [sum(x == y for x, y in zip(terms, borrowed, strict=True))]])
        for (left, left_mass), (right, right_mass) in product(*target_weights):
            terms = (*origin, left, right)
            probabilities = tuple(outcome(visible[tool][0], effect, cell) for tool, effect in enumerate(terms) for cell in CELLS)
            states.append((probabilities, left_mass * right_mass))
    assert states
    return states


def marginal_counts(states, points):
    return {point: sum(mass * bits[point] for bits, mass in states) for point in points}


def value_of_reading(states, points, action, counts, total):
    selected = counts[action]
    if selected == 0 or selected == total:
        return Fraction(0)
    reading_one = [(bits, mass) for bits, mass in states if bits[action]]
    transfer = [point for point in points if point != action]
    joint = marginal_counts(reading_one, transfer)
    return sum((Fraction((total * joint[query] - selected * counts[query]) ** 2,
                         total ** 2 * selected * (total - selected)) for query in transfer), Fraction(0)) / len(points)


def captured_prefix(db, row, split):
    index, group = row["world"], row["group"]
    policies, support = partial_world(f"{split}-{group}", index, shifted=group == "shifted")
    observed = [{cell: actual(db, policies, tool, cell, 1, f"audit-{group}-{index}-{tool}-{cell}")
                 for cell in CELLS if (tool, cell, 1) in support} for tool in range(4)]
    assert [list(source.items()) for source in observed[:2]] == [list(map(tuple, source)) for source in row["observedSources"]]
    if "targetEvidence" in row:
        assert all(list(observed[tool].items()) == list(map(tuple, row["targetEvidence"][str(tool)])) for tool in TARGETS)
    return observed


def diagnose(row, visible):
    shifted = row["group"] == "shifted"
    states = posterior(visible, shifted)
    points = [4 * tool + cell for tool, cell in row["inputs"]]
    assert all(cell not in visible[tool] for tool, cell in row["inputs"])
    legal = {"source": [], "target": []}
    for tool, visited in enumerate(visible):
        group = "source" if tool < 2 else "target"
        legal[group].extend(4 * tool + cell for cell in CELLS if cell not in visited and
                            any((cell ^ old).bit_count() == 1 for old in visited))
    counts = marginal_counts(states, set(points).union(*legal.values()))
    total = sum(mass for _, mass in states)
    oracle = [counts[point] / total for point in points]
    single = {}
    for tool in TARGETS:
        sibling = 5 - tool
        prefix = [records if index != sibling else {0: records[0]} for index, records in enumerate(visible)]
        individual = posterior(prefix, shifted)
        mass = sum(weight for _, weight in individual)
        single.update({point: count / mass for point, count in marginal_counts(individual, [p for p in points if p // 4 == tool]).items()})
    recorded = row["probabilities"]["oracle_family"]
    assert max(abs(single[point] - value) for point, value in zip(points, recorded, strict=True)) < 1e-12
    direct_regrets = {name: mean((p - q) ** 2 for p, q in zip(row["probabilities"][name], oracle, strict=True)) for name in DIRECT}
    reads = {group: max(((value_of_reading(states, points, action, counts, total), -action) for action in actions), default=(0, 0))
             for group, actions in legal.items()}
    return {"world": row["world"], "group": row["group"], "conditionalBayesRisk": mean(q * (1 - q) for q in oracle),
            "directRegrets": direct_regrets, "singleTargetRegret": mean((p - q) ** 2 for p, q in zip(recorded, oracle, strict=True)),
            "realizedOracleBrier": mean((p - label) ** 2 for p, label in zip(oracle, row["labels"], strict=True)),
            "maxExpectedReadingGain": {group: float(gain) for group, (gain, _) in reads.items()},
            "highestValueReading": {group: [-action // 4, -action % 4] for group, (_, action) in reads.items()}}


def audit(report):
    run = report["run"]
    split = {474: "physical", 475: "capability-physical"}[run]
    rows = report["rows"]
    prospective = [{key: value for key, value in row.items() if key not in {"scores", "labels"}} for row in rows]
    assert sha256(json.dumps(prospective, sort_keys=True).encode()).hexdigest() == report["forecastCommitment"]
    with closing(policy_source()) as db:
        evidence = [diagnose(row, captured_prefix(db, row, split)) for row in rows]
    groups = {"all": evidence}
    groups.update({group: [row for row in evidence if row["group"] == group] for group in ("stable", "shifted")})
    summary = {}
    for name, cohort in groups.items():
        regrets = {rule: mean(row["directRegrets"][rule] for row in cohort) for rule in DIRECT}
        summary[name] = {"directSameInformationRegrets": regrets, "minimumDirectExpectedRegret": min(regrets.values()),
                         "oracleConditionalBrier": mean(row["conditionalBayesRisk"] for row in cohort),
                         "oracleRealizedBrier": mean(row["realizedOracleBrier"] for row in cohort),
                         "gainFromSiblingTargetEvidence": mean(row["singleTargetRegret"] for row in cohort),
                         "maxExpectedSourceReadingGain": mean(row["maxExpectedReadingGain"]["source"] for row in cohort),
                         "maxExpectedTargetReadingGain": mean(row["maxExpectedReadingGain"]["target"] for row in cohort)}
    return {"dataRun": run, "forecastCommitmentVerified": True, "worlds": len(evidence), "summary": summary, "rows": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({"run": 476, "datasets": [audit(json.loads(path.read_text())) for path in args.reports]},
                     indent=2, sort_keys=True))

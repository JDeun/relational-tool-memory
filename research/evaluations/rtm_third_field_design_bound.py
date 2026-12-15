"""Enumerate whether an adaptive intervention can beat the best fixed intervention."""

from collections import Counter
from itertools import combinations
import json

from rtm_third_field_acquisition import bit, known_prior


def posterior_cells(prior, observed, unknown):
    # Store unconditioned probability mass for each observation and action/query outcome.
    masses = Counter()
    tables = {}
    pairs = tuple(combinations(unknown, 2))
    for mask, probability in enumerate(prior):
        if probability == 0:
            continue
        evidence = tuple(bit(mask, point) for point in observed)
        masses[evidence] += probability
        table = tables.setdefault(evidence, Counter())
        for left, right in pairs:
            a, q = bit(mask, left), bit(mask, right)
            table[left, right, a, q] += probability
            table[right, left, q, a] += probability
    return masses, tables


def risks(table, actions, queries):
    risk = {}
    for action in actions:
        residual = 0.
        for query in queries:
            for action_result in (0, 1):
                allowed = table[action, query, action_result, 0]
                rejected = table[action, query, action_result, 1]
                if allowed + rejected:
                    residual += allowed * rejected / (allowed + rejected)
        risk[action] = residual / len(queries)
    return risk


def score(observed, actions, queries, evidence_mass, tables):
    fixed, selected = Counter(), Counter()
    adaptive = 0.
    for evidence, table in tables.items():
        loss = risks(table, actions, queries)
        best = min(actions, key=lambda action: (round(loss[action], 14), action))
        adaptive += loss[best]
        selected[best] += evidence_mass[evidence]
        fixed.update(loss)
    return {
        "observed": observed, "actions": actions, "queries": queries, "expectedBrier": adaptive,
        "fixedBrier": dict(fixed), "gainOverBestFixed": min(fixed.values()) - adaptive,
        "optimalSelectionShare": {action: selected[action] for action in actions},
    }


def cases(prior, layouts):
    for observed in layouts:
        unknown = tuple(point for point in range(8) if point not in observed)
        masses, tables = posterior_cells(prior, observed, unknown)
        for count in (2, 3):
            for actions in combinations(unknown, count):
                for queries in combinations([point for point in unknown if point not in actions], 2):
                    yield score(observed, actions, queries, masses, tables)


def summarize(prior):
    options = sorted(cases(prior, combinations(range(8), 3)),
                     key=lambda candidate: candidate["gainOverBestFixed"], reverse=True)
    never_toggled = [case for case in options if all(point < 4 for point in case["observed"])
                     and any(point < 4 for point in case["actions"]) and any(point >= 4 for point in case["actions"])
                     and all(point >= 4 for point in case["queries"])]
    candidates = [case for case in never_toggled if case["gainOverBestFixed"] >= .01 and
                  sum(share >= .15 for share in case["optimalSelectionShare"].values()) >= 2]
    # R555 used three held outcomes. Its risk is reported separately from the two-query grid.
    observed, actions, queries = (0, 1, 2), (3, 4), (5, 6, 7)
    masses, tables = posterior_cells(prior, observed, (3, 4, 5, 6, 7))
    return {"original": score(observed, actions, queries, masses, tables),
            "layouts": len(options), "newFieldLayouts": len(never_toggled),
            "best": options[0], "bestNewField": never_toggled[0], "viableNewFieldLayouts": len(candidates)}


def main():
    familiar, switched = (known_prior(panel) for panel in (0, 1))
    pooled = tuple((left + right) / 2 for left, right in zip(familiar, switched, strict=True))
    priors = {"familiar": familiar, "switched": switched, "pooled": pooled}
    report = {"run": 556, "panels": {name: summarize(prior) for name, prior in priors.items()}}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

from itertools import combinations
import json
from math import comb
from random import Random

from rtm_evidence_quorum import independent_majority


WORKERS = range(5)
INDEPENDENT = (0, 1, 2, 3, 4)
PAIRED = (0, 0, 2, 3, 4)
SHARED = (0, 0, 0, 0, 4)


def trials(seed, cohort, domains):
    random = Random(f"rtm/205/{seed}/{cohort}")
    for i in range(128):
        strict, damaged = (i // 2) % 2, i % 2
        data = f'"line-{cohort}-{i}' + ('\n' if damaged else '-') + 'end"'
        flips = {domain: random.random() < 0.125 for domain in sorted(set(domains))}
        outcomes = []
        for domain in domains:
            try:
                json.loads(data, strict=bool(strict))
                outcome = 0
            except json.JSONDecodeError:
                outcome = 1
            outcomes.append(outcome ^ flips[domain])
        yield (strict, damaged), strict & damaged, tuple(outcomes)


def suspected_groups(canaries):
    errors = [{i for i, (_, expected, outcomes) in enumerate(canaries) if outcomes[lane] != expected} for lane in WORKERS]
    groups = list(WORKERS)
    n = len(canaries)
    for first, second in combinations(WORKERS, 2):
        a, b = len(errors[first]), len(errors[second])
        common = len(errors[first] & errors[second])
        # Use exact integer arithmetic for the one-sided hypergeometric test.
        favorable = sum(comb(b, shared) * comb(n - b, a - shared) for shared in range(max(common, a + b - n), min(a, b) + 1))
        if 1000 * favorable <= comb(n, a):
            earlier, later = sorted((groups[first], groups[second]))
            groups = [earlier if group == later else group for group in groups]
    return tuple(groups)


def score(rows, groups):
    correct = wrong = held = 0
    for point, actual, outcomes in rows:
        votes = independent_majority([(point, group, outcome) for group, outcome in zip(groups, outcomes, strict=True)],
                                     minimum_agreement=4)
        if not votes:
            held += 1
        elif votes[0][1] == actual:
            correct += 1
        else:
            wrong += 1
    return {"correct": correct, "wrong": wrong, "abstained": held}


def main():
    reports = {}
    for name, domains in (("independent", INDEPENDENT), ("paired", PAIRED), ("shared", SHARED), ("shift", SHARED)):
        cases = []
        for seed in range(24):
            original_domains = INDEPENDENT if name == "shift" else domains
            original = suspected_groups(list(trials(seed, f"{name}/old-canary", original_domains)))
            current = suspected_groups(list(trials(seed, f"{name}/current-canary", domains)))
            held = list(trials(seed, f"{name}/holdout", domains))
            cases.append({"seed": seed, "detected": current, "matches": current == domains,
                          "declaredIndependent": score(held, INDEPENDENT), "oldCanaries": score(held, original),
                          "currentCanaries": score(held, current)})
        reports[name] = {"matched": sum(row["matches"] for row in cases),
                         "allAbstained": sum(row["currentCanaries"]["abstained"] == 128 for row in cases),
                         "scores": {arm: {key: sum(row[arm][key] for row in cases) for key in ("correct", "wrong", "abstained")}
                                    for arm in ("declaredIndependent", "oldCanaries", "currentCanaries")}, "cases": cases}
    passed = (reports["independent"]["matched"] >= 23 and reports["paired"]["matched"] >= 22
              and all(reports[name]["matched"] >= 22 and reports[name]["allAbstained"] == 24 for name in ("shared", "shift")))
    print(json.dumps({"run": 205, "canaryCountPerRound": 128, "perPairAlpha": 0.001,
                      "decision": "keep" if passed else "discard", "reports": reports}, indent=2))


if __name__ == "__main__":
    main()

"""Verify archived physical receipts and independently enumerate two-step policies."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from rtm_learned_source_acquisition import seal
from rtm_measured_relation_followup import ARMS, METERS, PATTERNS, Planning, summarize


def verify_report(report):
    outcomes = {"labels", "group"}
    forecast = outcomes | {"afterSecond", "forecasts", "changedOnCorrection"}
    for digest, removed in (("decisionCommitment", forecast | {"afterFirst"}), ("followupCommitment", forecast),
                            ("forecastCommitment", outcomes)):
        assert seal([{key: value for key, value in row.items() if key not in removed} for row in report["rows"]]) == report[digest]
    calls = Counter()
    rows = report["rows"]
    for row in rows:
        assert set(row["first"]) == set(row["afterFirst"]) == set(row["afterSecond"]) == set(row["forecasts"]) == set(ARMS)
        allowed = set(row["nativeOptions"]) | set(row["allowedMeter"])
        for method, first in row["first"].items():
            second = row["afterFirst"][method]["following"]
            assert first != second and {first, second} <= allowed and not {first, second}.intersection(row["queries"])
            path = tuple("meter" if isinstance(action, str) else "native" for action in (first, second))
            if method != "adaptive":
                assert path == (("meter", "native") if method == "greedy" else (method, method))
            calls.update(path)
            if method == "adaptive":
                calls.update((path[-1],))
    scores, intervals, gates = summarize(rows)
    assert calls == report["measurementAndProbeCalls"] and report["callsPerArm"] == 2 * len(rows)
    assert report["heldRequests"] == sum(len(row["labels"]) for row in rows)
    assert report["independentRechecks"] == len(rows) and gates == report["gates"] and all(gates.values()) == report["accepted"]
    for group in scores:
        assert all(abs(value - report["scores"][group][name]) < 1e-14 for name, value in scores[group].items())
    for name, bounds in intervals.items():
        assert all(abs(p - q) < 1e-14 for p, q in zip(bounds, report["pairedIntervals"][name], strict=True))


def risk_mass(states):
    mass = sum(weight for _, _, weight in states)
    if not mass:
        return Fraction(0)
    counts = [sum(weight * bits[query] for bits, _, weight in states) for query in (5, 6)]
    return sum(count * (mass - count) / mass for count in counts) / 2


def outcome(state, action):
    bits, readings, _ = state
    return bits[action] if isinstance(action, int) else readings[METERS.index(action)]


def exhaustive():
    actions = (1, 2, "queue_trace", "route_binding")
    for case in range(32):
        rng = Random(case)
        exact = {}
        for family in ("alpha", "beta"):
            counts = [rng.randint(1, 8) for _ in PATTERNS]
            exact[family] = [Fraction(count, sum(counts)) for count in counts]
        states = [(tuple(rng.randrange(2) for _ in range(16)), rng.randrange(1, 7), rng.choice(tuple(exact))) for _ in range(8)]
        expanded = [(bits, readings, probability * mass) for bits, mass, family in states
                    for readings, probability in zip(PATTERNS, exact[family], strict=True)]
        model = {family: list(map(float, values)) for family, values in exact.items()}
        choice, loss = Planning(model, (5, 6)).best(states, (), actions, paired=actions)
        mass = sum(weight for _, _, weight in expanded)
        alternatives = {}
        for first in actions:
            other = [action for action in actions if action != first]
            policies = []
            for next_steps in product(other, repeat=2):
                paths = [[row for row in expanded if outcome(row, first) == left and outcome(row, next_steps[left]) == right]
                         for left, right in product((0, 1), repeat=2)]
                policies.append(sum(map(risk_mass, paths)) / mass)
            alternatives[first] = min(policies)
        assert abs(loss - float(min(alternatives.values()))) < 1e-12
        assert abs(loss - float(alternatives[choice])) < 1e-12
    return 32


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, nargs="+")
    args = parser.parse_args()
    digests = {}
    frozen = []
    for path in args.report:
        encoded = path.read_bytes()
        report = json.loads(encoded)
        verify_report(report)
        digests[report["run"]] = sha256(encoded).hexdigest()
        if "calibrationSha256" in report:
            frozen.append((report["calibrationRun"], report["calibrationSha256"]))
    assert all(calibration in digests and digests[calibration] == digest for calibration, digest in frozen)
    print(json.dumps({"policyEnumerationCases": exhaustive(), "verifiedRuns": sorted(digests)}, sort_keys=True))

"""Cross the actual R528 native calls over all validators and compute an exact sensitivity bound."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import rtm_diagnostic_route_revalidation as trial


def matched_calls(archived):
    native = trial.validates
    replayed = Counter()

    def cross(kind, strict, serial):
        outcomes = {validator: native(validator, strict, serial) for validator in trial.TOOLS}
        assert len(set(outcomes.values())) == 1, (kind, strict, serial, outcomes)
        replayed.update(outcomes.keys())
        return outcomes[kind]

    def replay(payload):
        return trial.resolve(**payload)

    with patch.object(trial, "validates", cross):
        reproduced = trial.capture(dict.fromkeys(("openapi", "mcp"), replay))
    assert archived == {**reproduced, "release": archived["release"]}
    assert all(count == len(archived["rows"]) * archived["summary"]["actualCallsPerWorld"] for count in replayed.values())
    return dict(replayed)


def challenge_errors(rows):
    linked = [row for row in rows if row["anchor"]["routeBound"]]
    out = {}
    for tool in trial.TOOLS:
        chosen = [row for row in linked if row["tool"] == tool]
        losses = Counter()
        for row in chosen:
            outcome = row["held"][0]["rejected"]
            for arm in ("adaptive", "greedy"):
                probability = row["arms"][arm]["forecast"][0]
                losses[arm] += (probability >= .5) != outcome
        out[tool] = {"worlds": len(chosen), "wrongAdaptive": losses["adaptive"], "wrongGreedy": losses["greedy"]}
    return out


def sensitivity():
    _, plans, table = trial.calibrated(True)

    def losses(route_hits):
        states = list(trial.circuit(route_hits))
        outcome_mass = trial.mass(states)
        scores = {}
        for arm in ("adaptive", "greedy"):
            first, subsequent = plans[arm]
            error = Fraction()
            for signals, changed, weight in states:
                second = subsequent[signals[first]]
                probability = table[first, signals[first], second, signals[second]]
                error += weight * (probability - changed) ** 2
            scores[arm] = Fraction(3, 4) * error / outcome_mass
        return scores

    never, always = losses(0), losses(24)
    assert never["greedy"] == always["greedy"]
    floor = (never["adaptive"] - never["greedy"] + Fraction(1, 100)) / (never["adaptive"] - always["adaptive"])
    return {"greedyExpectedBrier": float(never["greedy"]),
            "adaptiveAtNoTraceHits": float(never["adaptive"]), "adaptiveAtAllTraceHits": float(always["adaptive"]),
            "traceAccuracyForOnePointGain": float(floor), "exactTraceAccuracyForOnePointGain": str(floor)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archived = json.loads(args.archive.read_text())
    result = {"run": archived["run"], "sourceRelease": archived["release"], "sourceSeals": archived["seal"],
              "nativeMatches": matched_calls(archived), "challengeErrors": challenge_errors(archived["rows"]),
              "sensitivity": sensitivity()}
    print(json.dumps(result, sort_keys=True, indent=2))

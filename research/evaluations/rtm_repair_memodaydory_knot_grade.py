"""Population validation of sealed KNOT choices and both contingent responses."""

import json
import sys
from collections import defaultdict
from fractions import Fraction as F
from math import comb
from pathlib import Path

import rtm_repair_memodaydory_knot_policy as p
from rtm_repair_memodaydory_knot_oracle import oracle


def world(row, theta):
    a, b, n, r, x = row
    prior = theta if b > a else 1 - theta
    evidence = (1 + 2 * prior) / 4 if x else (3 - 2 * prior) / 4
    mass = comb(n, r) * theta**r * (1 - theta) ** (n - r) * evidence
    return mass, p.gate(theta, int(b > a), x)


def mix(w, pair):
    return (1 - w) * pair[0] + w * pair[1]


def score(m, remote, k, pred):
    risk = accuracy = F(0)
    for z in (0, 1):
        weight = (1 + 2 * m[k]) / 4 if z else (3 - 2 * m[k]) / 4
        y = mix(remote, p.post(m, k, z))
        risk += weight * (y * (1 - pred[z]) ** 2 + (1 - y) * pred[z] ** 2)
        accuracy += weight * (y if p.bit(pred[z]) else 1 - y)
    return risk, accuracy


def restore(row, weights):
    a, b, n, r, x = row
    if not n:
        return False, False
    m = (F(a, 9), F(b, 9))
    j = int(b > a)
    # Exchangeable histories admit a canonical ordering. Retain each record.
    ledger = [1] * r + [0] * (n - r)

    def state():
        return p.read(p.predict_rate(len(ledger), sum(ledger), weights), j, x, m)

    start = state()
    saved = ledger[0]
    ledger[0] = 1 - saved
    changed = state()
    ledger.pop(0)
    withdrawn = state()
    rebuilt = p.read(p.predict_rate(n - 1, r - saved, weights), j, x, m)
    ledger.insert(0, saved)
    if state() != start or withdrawn != rebuilt:
        raise ArithmeticError("Restoration failed")
    return changed != start, p.choose(changed[0], m) != p.choose(start[0], m)


def compare(row, weights, selected):
    a, b, n, r, x = row
    m = (F(a, 9), F(b, 9))
    j = int(b > a)
    worlds = [world(row, t) for t in p.RATES]
    total = sum(w for w, _ in worlds)
    exact = oracle(*row)
    q = p.gate(p.predict_rate(n, r, weights), j, x)
    if (
        total / 3 != exact["mass"]
        or sum(w * u for w, u in worlds) / total != q
        or q != exact["remote"]
        or mix(q, m) != exact["before"]
    ):
        raise ArithmeticError("Location or pre-check belief mismatch")
    error = 0.0
    rate = p.predict_rate(n, r, weights)
    f, g = p.read(rate, j, x, m)
    error = max(error, abs(f - q), abs(g - mix(q, m)))
    for k in (0, 1):
        after = tuple(mix(q, p.post(m, k, z)) for z in (0, 1))
        if after != exact["post"][k] or score(m, q, k, after) != (
            exact["risk"][k],
            exact["accuracy"][k],
        ):
            raise ArithmeticError("Risk or branch mismatch")
        for z in (0, 1):
            f, g = p.read(rate, j, x, p.post(m, k, z))
            error = max(error, abs(f - q), abs(g - after[z]))
            if p.bit(g) != p.bit(after[z]):
                raise ArithmeticError("Marker decision mismatch")
    if error > 1e-12 or selected != int(exact["risk"][1] < exact["risk"][0]):
        raise ArithmeticError("Incorrect check selection or marker read")
    return worlds, m, error


def validate(rows, choices, predictions):
    weights = p.fit()
    if choices != p.streams(rows, weights) or predictions != p.streams(
        rows, weights, choices
    ):
        raise ValueError("Changed forecast")
    if any(stream["key"] != stream["direct"] for stream in (choices, predictions)):
        raise ValueError("Direct and marker paths disagree")
    sums = defaultdict(lambda: [F(0)] * 4)
    diagnostics = defaultdict(
        lambda: {"rows": 0, "edits": 0, "readChanges": 0, "actionChanges": 0}
    )
    max_error = 0.0
    for i, row in enumerate(rows):
        n = row[2]
        worlds, m, err = compare(row, weights, int(choices["key"][i]))
        max_error = max(max_error, err)
        checks = diagnostics[n]
        checks["rows"] += 1
        if n:
            change, flip = restore(row, weights)
            checks["edits"] += 1
            checks["readChanges"] += change
            checks["actionChanges"] += flip
        for arm in p.ARMS:
            k = int(choices[arm][i])
            # Score the proven equivalent exact probabilities to avoid
            # rounding error accumulating in the population sums.
            _, _, pred = p.plan(row, weights, "direct" if arm == "key" else arm, k)
            for t, (prob, q) in zip(p.RATES, worlds, strict=True):
                risk, acc = score(m, q, k, pred)
                match = q if k else 1 - q
                for tag in ("mixture", str(t)):
                    cell = sums[n, tag, arm]
                    for index, x in enumerate((1, risk, acc, match)):
                        cell[index] += prob * x

    output = {}
    passed = True
    for n in sorted(diagnostics):
        groups = output[str(n)] = {}
        for tag in ("mixture", *map(str, p.RATES)):
            report = groups[tag] = {}
            for arm in p.ARMS:
                mass, risk, acc, match = sums[n, tag, arm]
                expected = 56 * (3 if tag == "mixture" else 1)
                if mass != expected:
                    raise ArithmeticError("Missing population mass")
                report[arm] = {
                    "brier": str(risk / mass),
                    "accuracy": str(acc / mass),
                    "match": str(match / mass),
                }
        get = groups["mixture"]
        value = F(get["key"]["brier"])
        passed &= get["key"] == get["direct"] and (
            get["key"] == get["cue"]
            if n == 0
            else all(value < F(get[k]["brier"]) for k in ("cue", "count", "positive"))
        )
    return {
        "fit": [str(v) for v in weights],
        "population": output,
        "checks": {str(n): v for n, v in diagnostics.items()},
        "maxProbabilityError": max_error,
        "rows": len(rows),
        "markerEqualsDirect": True,
        "trustGate": passed,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = validate(
        list(p.design()), p.load(root, "choices"), p.load(root, "predictions")
    )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

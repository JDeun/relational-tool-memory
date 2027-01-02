"""SCOPE design law. Compute aggregate expectations without opening any realized test label."""

import hashlib
import json
import math
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def variance_reduction(s):
    return 9 * s**2 * (1 - s) ** 2 / ((1 + 3 * s) * (4 - 3 * s))


def components(m, lane, p, action):
    """Current effects are independent. p and action are determined before observing noise."""
    g = variance_reduction(m[lane])
    minimum = m[lane] * (1 - m[lane]) - g
    regret = g if action != lane else 0 * g
    error = (p - lane) ** 2 * ((m[1] - m[0]) ** 2 + variance_reduction(m[action]))
    return minimum, regret, error


def integrate(m, lane, p, action, anchor=0):
    """Integrate over both observation outcomes at the original decision threshold."""
    risk, accuracy = 0, 0
    for z in (0, 1):
        updated = list(m)
        s = m[action]
        mass = ((1 + 3 * s) if z else (4 - 3 * s)) / 5
        updated[action] = 4 * s / (1 + 3 * s) if z else s / (4 - 3 * s)
        actual = updated[lane]
        read = (1 - p) * updated[0] + p * updated[1]
        risk += mass * (actual * (1 - read) ** 2 + (1 - actual) * read**2)
        if anchor:
            actual, read = 1 - actual, 1 - read
        if isinstance(read, float) and abs(read - 0.5) < 1e-14:
            read = 0.5
        accuracy += mass * (actual if read > F(1, 2) else 1 - actual)
    return risk, accuracy


def enumerate_joint(m, lane, p, action):
    """Independent rational calculation from the joint event masses."""
    bins = [[F(0), F(0), F(0)] for _ in range(2)]
    for a, b, error in product(range(2), repeat=3):
        mass = (
            (m[0] if a else 1 - m[0])
            * (m[1] if b else 1 - m[1])
            * F(1 if error else 4, 5)
        )
        z = (a, b)[action] ^ error
        bins[z][0] += mass
        bins[z][1] += mass * a
        bins[z][2] += mass * b
    loss, accuracy = F(0), F(0)
    for bucket in bins:
        mass, u, v = bucket
        y = bucket[lane + 1]
        pred = ((1 - p) * u + p * v) / mass
        loss += y * (1 - pred) ** 2 + (mass - y) * pred**2
        accuracy += y if pred > F(1, 2) else mass - y
    return loss, accuracy


def design():
    identification = []
    margins = []
    tables = 0
    for a, b in product(range(6), repeat=2):
        m = F(a + 1, 7), F(b + 1, 7)
        if (a + b) % 2 == 0:
            identification.append(
                (m[0] - m[1]) ** 2 + sum(map(variance_reduction, m)) / 3
            )
        for lane, action in product(range(2), repeat=2):
            for weight in range(9):
                p = F(weight, 8)
                risk, accuracy = enumerate_joint(m, lane, p, action)
                if (risk, accuracy) != integrate(m, lane, p, action) or risk != sum(
                    components(m, lane, p, action)
                ):
                    raise ArithmeticError("Expected score mismatch")
                tables += 1
        if (a + b) % 2 == 1:
            for lane in (0, 1):
                exact = integrate(m, lane, F(lane), lane)
                fixed = integrate(m, lane, F(lane), 0)
                action = int(variance_reduction(m[1]) > variance_reduction(m[0]))
                blind = integrate(m, lane, F(1, 2), action)
                margins.append((*exact, *fixed, *blind))
    return {
        "checked": tables,
        "minTrainingSeparation": str(min(identification)),
        "population": {
            label: str(sum(values) / len(values))
            for label, values in zip(
                [
                    "optimalRisk",
                    "optimalAccuracy",
                    "knownFixedRisk",
                    "knownFixedAccuracy",
                    "uniformRisk",
                    "uniformAccuracy",
                ],
                zip(*margins, strict=True),
                strict=True,
            )
        },
    }


def summarize(priors, choices, weights, anchors):
    """Each reported group averages over at least 576 rows."""
    if (
        len(priors) != 1728
        or len(choices) != 1728
        or len(weights) != 1728
        or set(choices) - set("01")
    ):
        raise ValueError("Unexpected study layout")
    if len(anchors) != 144 or set(anchors) - {0, 1}:
        raise ValueError("Invalid baseline")
    rows = {}
    for i, (pair, choice, gate) in enumerate(
        zip(priors, choices, weights, strict=True)
    ):
        m = tuple(map(float, pair))
        p = float(gate)
        if (
            len(m) != 2
            or not all(0 < s < 1 and abs(7 * s - round(7 * s)) < 1e-12 for s in m)
            or not 0 <= p <= 1
        ):
            raise ValueError("Expected valid priors and mixture")
        lane = (i // 2) % 2
        action = int(choice)
        best, loss, reading = components(m, lane, p, action)
        # An exact decision tie is unchanged by flipping the baseline only
        # when the label is also balanced. Use the sealed anchor when needed.
        risk, accuracy = integrate(m, lane, p, action, anchors[i // 12])
        if abs(risk - best - loss - reading) > 1e-12:
            raise ArithmeticError("Bad decomposition")
        values = (best, loss, reading, risk, accuracy)
        for group in (
            "all",
            ("en", "ko")[i % 2],
            ("plain", "paraphrase", "distractor")[(i // 4) % 3],
        ):
            rows.setdefault(group, []).append(values)
    return {
        group: {
            name: math.fsum(column) / len(records)
            for name, column in zip(
                (
                    "floor",
                    "choiceLoss",
                    "readingLoss",
                    "expectedBrier",
                    "expectedAccuracy",
                ),
                zip(*records, strict=True),
                strict=True,
            )
        }
        for group, records in rows.items()
    }


def evaluate(src, dest):
    import numpy as np
    from rtm_repair_memodaydory_scope_grade import CHOICE_ARMS, SEEDS

    hashes = {
        file: digest
        for digest, file in (
            line.split() for line in (src / "policy.sha256").read_text().splitlines()
        )
    }
    for path in (dest / "policy.npz", dest / "policy.json", src / "choices.json"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError("Wrong policy")
    actions = json.loads((src / "choices.json").read_text())
    if (
        hashlib.sha256((src / "history.json").read_bytes()).hexdigest()
        != json.loads((dest / "policy.json").read_text())["inputs"]["history.json"]
    ):
        raise ValueError("Wrong history")
    anchors = [
        v["anchor"][2]
        for v in json.loads((src / "history.json").read_text())["validation"]
    ]
    report = {"verification": design(), "arms": {}}
    with np.load(dest / "policy.npz", allow_pickle=False) as data:
        m = data["priors"]
        for seed in SEEDS:
            report["arms"][seed] = {
                arm: summarize(
                    m, actions[seed][arm], data[f"{seed}_mix_{arm}"], anchors
                )
                for arm in CHOICE_ARMS
            }
    with (dest / "expectation.json").open("x") as fp:
        json.dump(report, fp, allow_nan=False, sort_keys=True, indent=2)
        fp.write("\n")
    print("completed expectation", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(json.dumps(design(), sort_keys=True))
    else:
        evaluate(*map(Path, sys.argv[1:]))

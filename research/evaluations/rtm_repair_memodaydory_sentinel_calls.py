"""Two synthetic tools share at most a class. The hidden bits are disjoint."""

import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

REG = "ee9e35e9607f5f35545d9f903bce62fda61e0d64"
FAMILIES = ("S", "A", "I")
PANELS = {"shared": (2, 0, 2), "competing": (1, 1, 2)}
LEVELS = tuple(F(i, 4) for i in range(5))
POLICIES = (
    "base",
    "full",
    "oracle",
    "estimate",
    "cautious",
    "irrelevant",
    "wrongUpdate",
)


def device(kind, bits, probe):
    if (
        kind not in FAMILIES
        or type(probe) is not bool
        or type(bits) is not int
        or not 0 <= bits < (64 if probe else 16)
    ):
        raise ValueError("Invalid world")

    def call(x, setting):
        if (
            type(x) is not int
            or x not in ((2, 4, 5) if probe else (2, 4))
            or type(setting) is not int
            or setting not in (0, 1)
        ):
            raise ValueError("Unknown tool input")
        # Two independent bits per input. Some effects are constrained by law.
        offset = {2: 0, 4: 2, 5: 4}[x]
        baseline = (bits >> offset) & 1
        effect = (bits >> (offset + 1)) & 1
        if x == 4 and kind != "I":
            effect = ((bits >> 1) & 1) ^ int(kind == "S")
        return baseline ^ (setting & effect)

    return call


def worlds():
    for a, b, i, j in product(FAMILIES, FAMILIES, range(64), range(16)):
        yield a, b, device(a, i, True), device(b, j, False)


def signals(first, branch, target):
    if not (len(first) == 2 and len(branch) == 2 and len(target) == 3):
        raise ValueError("Expected only the chosen branch and anchor")
    if any(type(v) is not int or v not in (0, 1) for v in first + branch + target):
        raise ValueError("Invalid response")
    return first[0] ^ first[1] ^ branch[0] ^ branch[1], target[0] ^ target[1] ^ target[
        2
    ] ^ 1


def probe(sentinel, target):
    def pair(x):
        return tuple(sentinel(x, k) for k in (0, 1))

    first, same, other = pair(2), pair(4), pair(5)
    visible = (target(2, 0), target(4, 0), target(4, 1))
    passed, forecast = signals(first, same, visible)
    irrelevant, control = signals(first, other, visible)
    if forecast != control:
        raise ArithmeticError("Wrong baseline")
    return "".join(
        map(str, first + same + other + visible + (passed, irrelevant, forecast))
    )


def prior(panel):
    if panel == "shared":
        return F(3, 4), F(1, 2), F(5, 6), F(5, 8), F(1, 8)
    if panel == "competing":
        return F(1, 2), F(1, 4), F(3, 4), F(1, 2), F(1, 4)
    raise ValueError("Unknown mixture")


def rates(panel, r, k):
    if type(k) is not int or k not in range(33) or r not in LEVELS:
        raise ValueError("Outside calibration panel")
    mu, fail, passed, null, slope = prior(panel)
    estimate = max(F(0), min(F(1), (F(k, 32) - null) / slope))
    tail = sum(comb(32, i) * null**i * (1 - null) ** (32 - i) for i in range(k, 33))
    trust = (
        F(0),
        F(1),
        r,
        estimate,
        estimate / 2 if tail <= F(1, 20) else F(0),
        F(0),
        F(1),
    )
    # All estimators except the oracle are independent of r. The oracle
    # is an analytic upper bound, not an observable feature.
    return {
        name: [str(u), str(mu + u * (fail - mu)), str(mu + u * (passed - mu))]
        for name, u in zip(POLICIES, trust, strict=True)
    }


def table():
    return {
        panel: {str(r): [rates(panel, r, k) for k in range(33)] for r in LEVELS}
        for panel in PANELS
    }


def predict():
    return {
        "registration": REG,
        "columns": [
            "x2s0",
            "x2s1",
            "x4s0",
            "x4s1",
            "x5s0",
            "x5s1",
            "t2s0",
            "t4s0",
            "t4s1",
            "same",
            "other",
            "mirror",
        ],
        "observations": [probe(first, second) for _, _, first, second in worlds()],
        "policies": table(),
    }


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(folder, stage, seal=None):
    raw, targets = folder / "predictions.json", folder / "targets.json"
    if targets.exists():
        raise FileExistsError(targets)
    if stage == "predict" and not raw.exists() and seal is None:
        dest = raw
        data = predict()
    elif stage == "observe" and sha(raw) == seal:
        dest = targets
        data = {
            "registration": REG,
            "predictions": seal,
            "target": "".join(str(t(2, 1)) for _, _, _, t in worlds()),
        }
    else:
        raise ValueError("Wrong stage or missing predictions")
    with dest.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    folder, stage, *args = sys.argv[1:]
    run(Path(folder), stage, *args)

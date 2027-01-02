"""YEW. Exact, branch-local integration of frozen policies under a MAPLE installation."""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from pathlib import Path

import rtm_repair_memodaydory_maple as maple

Q = (F(1, 8), F(1, 2), F(7, 8))
EVENT_DEN = 4 * 16 * 32**5
CALIBRATIONS = 15
PAIRS = tuple(product(maple.SIGNS, repeat=2))


def positive(hw, port, r):
    """Numerator over 32. Calibration uses a fresh fair X and Y for every event."""
    if port not in range(4):
        raise ValueError("unknown calibration probe")
    col = port + 3
    j = hw.order[col]
    if j != 6:
        return 16
    accuracy = maple.CORRECT[j]
    return accuracy if hw.signs[col] * r > 0 else 32 - accuracy


def calibration(hw, port, q):
    p = (
        sum(
            weight * positive(hw, port, r)
            for weight, r in zip((1 - q, q), maple.SIGNS, strict=True)
        )
        / 32
    )
    a, b = p.numerator, p.denominator
    cells = [
        comb(CALIBRATIONS, k) * a**k * (b - a) ** (CALIBRATIONS - k)
        for k in range(CALIBRATIONS + 1)
    ]
    if sum(cells) != b**CALIBRATIONS:
        raise ArithmeticError("calibration mass")
    return p, cells


def channel(hw, col, source):
    j = hw.order[col]
    p = maple.CORRECT[j]
    return p if hw.signs[col] * source[j] > 0 else 32 - p


def condition(hw, r):
    """Joint masses of (XY, ABC) and conditional probe probabilities for a given R."""
    rows = []
    for index, (x, y) in enumerate(PAIRS):
        ticks = [0] * 8
        for f in maple.SIGNS:
            fplus = 3 if r == -1 else 5
            mass = fplus if f > 0 else 16 - fplus
            a, b = (x * f, y) if r < 0 else (x, y * f)
            source = (a, b, x * y * f, x, y, x * y, r)
            probs = [channel(hw, i, source) for i in range(3)]
            for abc in range(8):
                ticks[abc] += mass * prod(
                    p if abc & (4 >> i) else 32 - p for i, p in enumerate(probs)
                )
        if sum(ticks) != 16 * 32**3:
            raise ArithmeticError("event mass")
        # The last four physical channels do not depend on F.
        probes = tuple(
            channel(hw, col, (0, 0, 0, x, y, x * y, r)) for col in range(3, 7)
        )
        rows.append((index, ticks, probes))
    return rows


def leaves(tree, probes):
    """Expand a requested probe only. Integrate unused draws with unit mass."""
    if len(tree) != 7:
        raise ValueError("expected a binary tree of depth two")

    def visit(i, seen, weight):
        if tree[i] not in "01234567":
            raise ValueError("missing or invalid reachable decision")
        code = int(tree[i])
        if code < 4:
            yield code, len(seen), weight * 32 ** (2 - len(seen))
            return
        j = code - 4
        if j in seen or len(seen) >= 2:
            raise ValueError("repeated probe or excess depth")
        p = probes[j]
        yield from visit(2 * i + 1, (*seen, j), weight * (32 - p))
        yield from visit(2 * i + 2, (*seen, j), weight * p)

    yield from visit(0, (), 1)


def evaluate(rows, table):
    """For each calibration count return integer X, Y, XY, joint and call totals."""
    if len(table) != 16:
        raise ValueError("need all calibration counts")
    cached = {}
    answer = []
    for schedule in table:
        if len(schedule) != 8:
            raise ValueError("expected all ABC patterns")
        key = tuple(schedule)
        if key not in cached:
            scores = [0] * 5
            total = 0
            for xy, ticks, probes in rows:
                for abc, tree in enumerate(schedule):
                    for prediction, depth, weight in leaves(tree, probes):
                        w = weight * ticks[abc]
                        diff = xy ^ prediction
                        scores[0] += w * ((diff & 2) == 0)
                        scores[1] += w * ((diff & 1) == 0)
                        scores[2] += w * (diff in (0, 3))
                        scores[3] += w * (diff == 0)
                        scores[4] += w * depth
                        total += w
            if total != EVENT_DEN or sum(scores[:3]) != total + 2 * scores[3]:
                raise ArithmeticError("inconsistent terminal decisions")
            cached[key] = tuple(scores)
        answer.append(cached[key])
    return answer


def expectation(rows, counts):
    denominator = EVENT_DEN * sum(counts)
    return tuple(
        F(sum(w * v for w, v in zip(counts, col, strict=True)), denominator)
        for col in zip(*rows, strict=True)
    )


def metrics(values):
    x, y, relation, joint, calls = values
    return {
        "qhit": [x, y, relation],
        "hit": (x + y + relation) / 3,
        "joint": joint,
        "calls": calls,
        "net": joint - calls / 64,
    }


def score(device):
    seed = device["device"]
    port = device["port"]
    hw = maple.wiring(seed)
    rows = [condition(hw, r) for r in maple.SIGNS]
    policies = {
        name: [evaluate(group, table) for group in rows]
        for name, table in device["policies"].items()
    }
    conditions = {}
    rates = {}
    for q in Q:
        p, weights = calibration(hw, port, q)
        rates[str(q)] = p
        result = {}
        for name, both in policies.items():
            # Calibration events are independent of this event's R at fixed q.
            lo, hi = (expectation(branch, weights) for branch in both)
            mixed = tuple((1 - q) * a + q * b for a, b in zip(lo, hi, strict=True))
            result[name] = {
                **metrics(mixed),
                "by_r": {"-1": metrics(lo), "1": metrics(hi)},
            }
        conditions[str(q)] = result
    return {"device": seed, "port": port, "conditions": conditions, "positive": rates}


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([score(d) for d in devices], default=str, sort_keys=True))

"""YAW. Unknown fixed polarity on a new tool. Exact two-probe oracle controls."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

HS = (0, 1, 4, 7, 8)  # eighths
KINDS = ("F", "Z", "joint")
STATES = tuple(product((1, 4, 7), (1, 3)))
METHODS = ("none", "Z", "E", "full", "blind")
TOTAL = 64**4  # mixture and hazard jointly /64, then three events each /64


def mixtures(n=8, d=6):
    if d == 1:
        yield (n,)
        return
    for a in range(n + 1):
        for tail in mixtures(n - a, d - 1):
            yield (a, *tail)


def cell(p, r):
    """Use integer eighths. F and Z share a final event, probes use fresh events."""
    response = ((8 - p) * (8 - r), (8 - p) * r, p * r, p * (8 - r))
    z = response[1] + response[3]
    step = (64 - z, z, 64 - 8 * r, 8 * r)
    reach = (64**2, *(64 * x for x in step), *(x * y for x in step for y in step))
    return [s * y for s in reach for y in response]


def kernel(h):
    # The polarity is drawn ONCE per tool. Mix complete trees, not individual probes.
    atoms = []
    for p, e in STATES:
        usual = cell(p, e)
        flipped = cell(p, 8 - e)
        atoms.append([(8 - h) * x + h * y for x, y in zip(usual, flipped, strict=True)])
    return tuple(zip(*atoms, strict=True))


def law(weights, columns):
    a, b, c, d, e, f = weights
    flat = [
        a * u + b * v + c * w + d * x + e * y + f * z for u, v, w, x, y, z in columns
    ]
    rows = [tuple(flat[i : i + 4]) for i in range(0, 84, 4)]
    if sum(rows[0]) != TOTAL:
        raise ArithmeticError("Prior mass")
    for i in range(5):
        for j in (4 * i + 1, 4 * i + 3):
            if any(rows[j][k] + rows[j + 1][k] != rows[i][k] for k in range(4)):
                raise ArithmeticError("Probe mass conservation")
    return rows


def marginal(row, kind):
    a, b, c, d = row
    if kind == "F":
        return (a + b, c + d)
    if kind == "Z":
        return (a + c, b + d)
    if kind == "joint":
        return row
    raise ValueError(kind)


class Score(NamedTuple):
    twice_h: int
    both: int
    checks: int

    def net(self):
        return 32 * (self.twice_h + 2 * self.both) - self.checks

    def public(self, n=1):
        m = n * TOTAL
        return {
            "H": Q(self.twice_h, 2 * m),
            "J": Q(self.both, m),
            "checks": Q(self.checks, m),
            "net": Q(self.net(), 128 * m),
        }


def stop(y, answer=None):
    if len(y) == 2:
        if answer is None:
            answer = int(y[1] > y[0])
        return Score(2 * y[answer], y[answer], 0), answer
    if answer is None:
        answer = max(range(4), key=lambda a: 3 * y[a] - y[3 - a])
    return Score(sum(y) + y[answer] - y[3 - answer], y[answer], 0), answer


def combine(left, right, mass):
    return Score(
        left.twice_h + right.twice_h,
        left.both + right.both,
        left.checks + right.checks + mass,
    )


def solve(rows, kind, fixed=None):
    terminal = []
    answers = []
    for i, row in enumerate(rows):
        score, answer = stop(
            marginal(row, kind), None if fixed is None else fixed[1][i]
        )
        terminal.append(score)
        answers.append(answer)
    if fixed is not None:
        actions = fixed[0]
        for i in range(4, -1, -1):
            if actions[i]:
                j = 4 * i + 2 * actions[i] - 1
                terminal[i] = combine(terminal[j], terminal[j + 1], sum(rows[i]))
        return terminal[0]
    out = {"none": terminal[0]}
    for name, channels in (("Z", (1,)), ("E", (2,)), ("full", (1, 2))):
        value = terminal.copy()
        actions = [0] * 5
        for i in range(4, -1, -1):
            m = sum(rows[i])
            for channel in channels:
                j = 4 * i + 2 * channel - 1
                found = combine(value[j], value[j + 1], m)
                if found.net() > value[i].net():
                    value[i] = found
                    actions[i] = channel
        out[name] = value[0]
    return out, (actions, answers)


def witness():
    weights = (4, 0, 0, 0, 4, 0)
    rows = law(weights, kernel(4))
    best, policy = solve(rows, "F")
    # First ask Z. Then ask E on both reachable branches. Reply with their XOR.
    forced = ([1, 2, 2, 0, 0], [0] * 21)
    for z, e in product((0, 1), repeat=2):
        forced[1][4 * (1 + z) + 3 + e] = z ^ e
    xor = solve(rows, "F", forced)
    if xor != best["full"] or xor.public()["H"] != Q(337, 512):
        raise ArithmeticError("XOR witness")
    if any(best[m].net() != 64 * TOTAL for m in ("none", "Z", "E")):
        raise ArithmeticError("Uninformative isolated channel")
    return {
        "weights": weights,
        "h": Q(1, 2),
        "kind": "F",
        "actions": policy[0],
        "xor": xor.public(),
        **{m: r.public() for m, r in best.items()},
    }


def run():
    grids = {h: kernel(h) for h in HS}
    sums = {(h, k): Counter() for h, k in product(HS, KINDS)}
    count = 0
    for w in mixtures():
        count += 1
        normal = {}
        symmetry = {}
        for h in HS:
            rows = law(w, grids[h])
            for kind in KINDS:
                scores, policy = solve(rows, kind)
                if not h:
                    normal[kind] = policy
                scores["blind"] = solve(rows, kind, normal[kind])
                if not h and scores["blind"] != scores["full"]:
                    raise ArithmeticError("Blind baseline")
                t = sums[h, kind]
                t["first", policy[0][0]] += 1
                for method, score in scores.items():
                    if (
                        scores["full"].net() < score.net()
                        or not 0 <= score.checks <= 2 * TOTAL
                    ):
                        raise ArithmeticError("Policy order")
                    t["wins", method] += int(scores["full"].net() > score.net())
                    for i, v in enumerate(score):
                        t[method, i] += v
                    if method != "blind":
                        symmetry[h, kind, method] = score.net()
                        if h >= 4 and score.net() != symmetry[8 - h, kind, method]:
                            raise ArithmeticError("Polarity complement")
    if count != 1287:
        raise ArithmeticError("Simplex coverage")
    rows = []
    for (h, kind), t in sums.items():
        metrics = {
            m: Score(*(t[m, i] for i in range(3))).public(count) for m in METHODS
        }
        net = metrics["full"]["net"]
        rows.append(
            {
                "h": Q(h, 8),
                "kind": kind,
                **metrics,
                "first": [t["first", i] for i in range(3)],
                "wins": {m: t["wins", m] for m in METHODS if m != "full"},
                "gain": {m: net - metrics[m]["net"] for m in METHODS if m != "full"},
            }
        )
    return {
        "experiment": "YAW",
        "priors": count,
        "cost": Q(1, 128),
        "firstOrder": ["stop", "Z", "E"],
        "witness": witness(),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str, separators=(",", ":")))

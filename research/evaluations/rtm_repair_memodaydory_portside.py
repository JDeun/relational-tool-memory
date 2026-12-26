"""PORTSIDE. Exact individual and paired decisions on a conditional simplex."""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

DEN = 24
FIRST = {"XOR": (0, 1, 1, 0), "OR": (0, 1, 1, 1)}
SECOND = {
    "A": (0, 0, 1, 1),
    "B": (0, 1, 0, 1),
    "Aonly": (0, 0, 1, 0),
    "Bonly": (0, 1, 0, 0),
}
ACTIONS = range(4)
WEIGHTS = tuple(F(k, 4) for k in range(5))


class Score(NamedTuple):
    # Units: 2*denominator for h, denominator for j and errors.
    h: int
    j: int
    wrong_first: int
    wrong_second: int
    wrong_both: int


def simplex(n):
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                yield a, b, c, n - a - b - c


def pushforward(latent, first, second):
    masses = [0] * 4
    for p, a, b in zip(latent, first, second, strict=True):
        masses[2 * a + b] += p
    return tuple(masses)


def score(masses, action):
    n = sum(masses)
    first = sum(p for t, p in enumerate(masses) if (t ^ action) & 2)
    second = sum(p for t, p in enumerate(masses) if (t ^ action) & 1)
    both = masses[action ^ 3]
    h = sum(p * (2 - (t ^ action).bit_count()) for t, p in enumerate(masses))
    j = masses[action]
    if j != n - first - second + both or h != 2 * n - first - second:
        raise ArithmeticError("Error overlap mismatch")
    if h != n + j - both:
        raise ArithmeticError("Opposite-corner identity failed")
    return Score(h, j, first, second, both)


def choose(scores, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Invalid joint weight")
    a, b = weight.numerator, weight.denominator

    # At zero use H, J. At one use J, H. Else use utility, H, J.
    def key(k):
        h, j = scores[k][:2]
        return (b - a) * h + a * 2 * j, h, j, -k

    return max(ACTIONS, key=key)


def frontier(masses):
    scores = [score(masses, k) for k in ACTIONS]
    left, right = choose(scores, F(0)), choose(scores, F(1))
    cut = None
    if left != right:
        if (left ^ right).bit_count() != 1:
            raise ArithmeticError("Not neighboring actions")
        loss = scores[left].h - scores[right].h
        gain = scores[right].j - scores[left].j
        # If x,y,z,w denote masses at left, right, opposite right, opposite
        # left, then gain + 3*loss/2 = n/2 - (y-z) - 2*w.
        if min(loss, gain) <= 0 or 2 * gain + 3 * loss > sum(masses):
            raise ArithmeticError("Tradeoff bound failed")
        cut = F(loss, loss + 2 * gain)
        for mix, expected in ((cut / 2, left), (cut, left), ((1 + cut) / 2, right)):
            if choose(scores, mix) != expected:
                raise ArithmeticError("Unexpected switching point")
    # Endpoint domination proves the result between the five tested weights.
    for candidate in scores:
        if not any(
            scores[i].h >= candidate.h and scores[i].j >= candidate.j
            for i in (left, right)
        ):
            raise ArithmeticError("A third action is nondominated")
    choices = [choose(scores, m) for m in WEIGHTS]
    if any(
        k != (right if cut is not None and m > cut else left)
        for m, k in zip(WEIGHTS, choices, strict=True)
    ):
        raise ArithmeticError("Weight grid disagrees with the analytic frontier")
    return scores, choices, cut


def describe(latent, masses, scores, choices, cut):
    n = sum(latent)
    return {
        "latent": latent,
        "outputs": masses,
        "marginalOnes": [masses[2] + masses[3], masses[1] + masses[3]],
        "actions": [f"{k:02b}" for k in choices],
        "switch": cut,
        "scores": {
            f"{k:02b}": {
                "H": F(row.h, 2 * n),
                "J": F(row.j, n),
                "errors": [F(v, n) for v in row[2:]],
            }
            for k, row in enumerate(scores)
        },
    }


def study(first, second):
    count = conflicts = 0
    totals = [[0] * 5 for _ in WEIGHTS]
    extreme = {}
    for latent in simplex(DEN):
        count += 1
        mass = pushforward(latent, FIRST[first], SECOND[second])
        scores, choices, cut = frontier(mass)
        l, r = choices[0], choices[-1]
        if cut is not None:
            conflicts += 1
            loss = F(scores[l].h - scores[r].h, 2 * DEN)
            gain = F(scores[r].j - scores[l].j, DEN)
            for key, value in (
                ("maxHLoss", loss),
                ("maxJGain", gain),
                ("maxCombined", gain + 3 * loss),
            ):
                if key not in extreme or value > extreme[key]["value"]:
                    extreme[key] = {
                        "value": value,
                        "case": describe(latent, mass, scores, choices, cut),
                    }
        for w, a, t in zip(WEIGHTS, choices, totals, strict=True):
            t[0] += scores[a].h
            t[1] += scores[a].j
            if cut is not None:
                t[2] += int(a == l)
                t[3] += int(a == r)
                t[4] += int(w == cut)
    return {
        "count": count,
        "conflicts": conflicts,
        "extrema": extreme,
        "totals": totals,
    }


def summarize(raw):
    n = raw["count"]
    result = {}
    for w, (h, j, l, r, ties) in zip(WEIGHTS, raw["totals"], strict=True):
        if l + r != raw["conflicts"]:
            raise ArithmeticError("Missing choice")
        a, b = F(h, 2 * DEN * n), F(j, DEN * n)
        result[str(w)] = {
            "meanH": a,
            "meanJ": b,
            "meanUtility": (1 - w) * a + w * b,
            "chooseHOnConflict": l,
            "chooseJOnConflict": r,
            "atSwitch": ties,
        }
    return {"count": n, "conflicts": raw["conflicts"], "weights": result}


def equal_marginals():
    # Both witnesses have strictly positive latent mass and unique joint modes.
    rows = []
    for latent in ((6, 9, 1, 8), (10, 5, 5, 4)):
        masses = pushforward(latent, FIRST["XOR"], SECOND["A"])
        rows.append(describe(latent, masses, *frontier(masses)))
    a, b = rows
    if a["marginalOnes"] != b["marginalOnes"] or a["actions"][-1] == b["actions"][-1]:
        raise ArithmeticError("Invalid marginal witness")
    return {"relations": "XOR+A", "cases": rows}


# Continuous sharpness: for 0 < u < 1/6, OR+Aonly with latent law
# (1/2-u, 2u, 1/2-u, 0) induces (1/2-u, 0, 2u, 1/2-u).
# H picks 10, J picks 00, loss=u and gain=1/2-3u. Individual
# suprema are not attained on the strict-conflict set.
def report():
    data = {f"{a}+{b}": study(a, b) for a, b in product(FIRST, SECOND)}
    totals = [
        list(map(sum, zip(*(row["totals"][i] for row in data.values()), strict=True)))
        for i in range(len(WEIGHTS))
    ]
    combined = {
        "count": sum(row["count"] for row in data.values()),
        "conflicts": sum(row["conflicts"] for row in data.values()),
        "totals": totals,
    }
    extrema = {}
    for name, row in data.items():
        for key, o in row["extrema"].items():
            if key not in extrema or o["value"] > extrema[key]["value"]:
                extrema[key] = {"relations": name, **o}
    return {
        "denominator": DEN,
        "order": ["00", "01", "10", "11"],
        "all": summarize(combined),
        "byRelation": {k: summarize(x) for k, x in data.items()},
        "gridExtrema": extrema,
        "equalMarginals": equal_marginals(),
        "continuousConflictBound": {
            "supHLoss": F(1, 6),
            "supJGain": F(1, 2),
            "maxJGainPlus3HLoss": F(1, 2),
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, default=str, indent=2))

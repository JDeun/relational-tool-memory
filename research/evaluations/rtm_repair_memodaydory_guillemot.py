"""GUILLEMOT. Can the second command be omitted from an inspection decision?

The seven response rows contain joint masses for answers zero and one.
Each entry is affine in the unread command probability x. Each action's
net is therefore affine between consecutive response crossings. A strict
winner at all these vertices is strictly best everywhere. The regret of
using an endpoint choice is also maximized at some vertex, since on each
interval it is a maximum of affine differences. An action certificate
alone does not guarantee the final answers are constant.
"""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

ACTIONS = ("none", "source", "A", "B")
RESPONSES = ((0,), (1, 2), (3, 4), (5, 6))
ENDS = ((0, 8), (8, 0), (1, 7), (1, 5), (3, 7))
ERRORS = (1, 6, 10, 15)
COST = F(1, 64)
DEN = 8 * 8 * 8 * 16


def joint(q8, a8, error16, end8, x):
    """Enumerate source R and both latent command bits at an exact x.

    Integer entries share denominator DEN times the denominator of x.
    The skip observation has one response. Others have responses 0, 1.
    """
    p, d = F(x).as_integer_ratio()
    if not 0 <= p <= d:
        raise ValueError("expected x in [0, 1]")
    cells = [[0, 0] for _ in range(7)]
    for r, a, b in product((0, 1), repeat=3):
        weight = (q8 if r else 8 - q8) * (a8 if a else 8 - a8) * (p if b else d - p)
        positive = end8[b if r else a]
        for y, chance in enumerate((8 - positive, positive)):
            mass = weight * chance
            cells[0][y] += 16 * mass
            for i, bit, error in ((1, r, error16), (3, a, 2), (5, b, 2)):
                cells[i + bit][y] += (16 - error) * mass
                cells[i + 1 - bit][y] += error * mass
    for rows in RESPONSES:
        for y in (0, 1):
            if sum(cells[j][y] for j in rows) != cells[0][y]:
                raise ArithmeticError("response marginal differs from no inspection")
    if sum(cells[0]) != DEN * d:
        raise ArithmeticError("joint mass not normalized")
    return tuple(map(tuple, cells))


def cuts(left, right):
    """Both endpoints are scaled by DEN. Identically tied rows predict zero."""
    points = {F(0), F(1)}
    for (n0, p0), (n1, p1) in zip(left, right, strict=True):
        a, b = p0 - n0, p1 - n1
        if a * b < 0:
            points.add(F(a, a - b))
    return sorted(points)


class Point(NamedTuple):
    x: F
    nets: tuple
    answers: tuple

    def winner(self):
        value = max(self.nets)
        return self.nets.index(value) if self.nets.count(value) == 1 else None

    def responses(self, act):
        return tuple(self.answers[i] for i in RESPONSES[act])


def evaluate(x, cells):
    scale = sum(cells[0])
    values = tuple(
        F(sum(max(cells[j]) for j in rows), scale) - (COST if act else 0)
        for act, rows in enumerate(RESPONSES)
    )
    return Point(F(x), values, tuple(int(p > n) for n, p in cells))


def points(q8, a8, error16, end8):
    args = q8, a8, error16, end8
    left, right = joint(*args, 0), joint(*args, 1)
    result = []
    for x in cuts(left, right):
        p, d = x.as_integer_ratio()
        cells = joint(*args, x)
        for a, b, observed in zip(left, right, cells, strict=True):
            if any((d - p) * a[y] + p * b[y] != observed[y] for y in (0, 1)):
                raise ArithmeticError("interpolated masses disagree with enumeration")
        result.append(evaluate(x, cells))
    return result


class Verdict(NamedTuple):
    endpoint: int | None
    certified: int | None
    omit: int | None
    loss: F
    at: Point | None


def assess(rows):
    act = rows[0].winner()
    if act is None or rows[-1].winner() != act:
        return Verdict(None, None, None, F(0), None)

    def gap(row):
        return row.nets[act] - max(v for j, v in enumerate(row.nets) if j != act)

    weakest = min(rows, key=gap)
    margin = gap(weakest)
    if margin <= 0:
        return Verdict(act, None, None, -margin, weakest)
    # Each response line is affine. Its sign class (>0 or <=0) is fixed
    # throughout if it is the same at both endpoints.
    fixed = all(row.responses(act) == rows[0].responses(act) for row in rows)
    if fixed != (rows[0].responses(act) == rows[-1].responses(act)):
        raise ArithmeticError("incorrect endpoint decision certificate")
    return Verdict(act, act, act if fixed else None, F(0), None)


def counts():
    return {
        "conditions": 0,
        "vertices": 0,
        "maxVertices": 0,
        "endpointStrict": 0,
        "intervalStrict": 0,
        "omitReading": 0,
        "actionOnly": 0,
        "falseCertificates": 0,
        "reversal": 0,
        "tieOnly": 0,
        "maxLoss": F(0),
        "byAction": {
            action: dict.fromkeys(
                (
                    "endpointStrict",
                    "intervalStrict",
                    "omitReading",
                    "reversal",
                    "tieOnly",
                ),
                0,
            )
            for action in ACTIONS
        },
    }


def record(stats, rows, verdict):
    stats["conditions"] += 1
    stats["vertices"] += len(rows)
    stats["maxVertices"] = max(stats["maxVertices"], len(rows))
    if verdict.endpoint is None:
        return
    arm = stats["byAction"][ACTIONS[verdict.endpoint]]

    def add(name):
        stats[name] += 1
        arm[name] += 1

    add("endpointStrict")
    if verdict.certified is None:
        stats["falseCertificates"] += 1
        add("reversal" if verdict.loss > 0 else "tieOnly")
        stats["maxLoss"] = max(stats["maxLoss"], verdict.loss)
    else:
        add("intervalStrict")
        if verdict.omit is not None:
            add("omitReading")
        else:
            stats["actionOnly"] += 1


def example(params, rows, verdict):
    q, a, e, end = params
    act = verdict.endpoint
    return {
        "q": F(q, 8),
        "a": F(a, 8),
        "sourceError": F(e, 16),
        "ending": tuple(F(t, 8) for t in end),
        "endpointChoice": ACTIONS[act],
        "loss": verdict.loss,
        "weakestX": verdict.at.x if verdict.at is not None else None,
        "vertices": [
            {
                "x": point.x,
                "nets": point.nets,
                "best": [
                    ACTIONS[i] for i, v in enumerate(point.nets) if v == max(point.nets)
                ],
                "answersForEndpointChoice": point.responses(act),
            }
            for point in rows
        ],
    }


def study():
    summary = counts()
    by_end = {f"{u}/8,{v}/8": counts() for u, v in ENDS}
    examples = {"worstReversal": None, "tieOnly": None, "actionOnly": None}
    for params in product(range(1, 8), range(9), ERRORS, ENDS):
        rows = points(*params)
        result = assess(rows)
        if result.loss > summary["maxLoss"]:
            examples["worstReversal"] = example(params, rows, result)
        if result.at is not None and result.loss == 0 and examples["tieOnly"] is None:
            examples["tieOnly"] = example(params, rows, result)
        if (
            result.certified is not None
            and result.omit is None
            and examples["actionOnly"] is None
        ):
            examples["actionOnly"] = example(params, rows, result)
        record(summary, rows, result)
        u, v = params[-1]
        record(by_end[f"{u}/8,{v}/8"], rows, result)
    if summary["conditions"] != 1260:
        raise ArithmeticError("incomplete grid")
    for s in (summary, *by_end.values()):
        if (
            s["endpointStrict"] != s["intervalStrict"] + s["falseCertificates"]
            or s["falseCertificates"] != s["reversal"] + s["tieOnly"]
            or s["intervalStrict"] != s["omitReading"] + s["actionOnly"]
        ):
            raise ArithmeticError("certificate counts inconsistent")
    return {
        "summary": summary,
        "byEnding": by_end,
        "examples": examples,
        "actions": ACTIONS,
        "cost": COST,
        "note": (
            "The endpoint choice must win strictly at both ends. Reversal includes "
            "any strict interior loss. TieOnly counts failures without a strict loss. "
            "OmitReading requires a strict common action and an answer constant in x "
            "separately for each possible response to that action. Answer ties predict zero."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )

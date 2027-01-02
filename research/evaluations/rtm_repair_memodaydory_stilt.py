"""STILT. Exact compression of repeated inputs for quadratic kernel ridge.

For group g, all n_g rows have the same fitted value f_g. The individual
equations are f_g + lambda * alpha_i = y_i. Summing and dividing by n_g
gives f_g + (lambda / n_g) * beta_g = mean_g(y), where beta_g is the sum
of the original coefficients. The regularized systems are positive definite.
Equal coefficient sums imply identical predictions for every query.

Only exact equality of unit vectors is used. This does not license merging
nearby floats. Storage counts refer to the basis and dual coefficients
only, excluding the separate history needed to change a fit.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import lcm
from typing import NamedTuple

RIDGE = Q(1, 1000)
TOOLS = (0, 1, 2)
AXES = ((1, 0), (0, 1), (Q(3, 5), Q(4, 5)))
PRIVATE = ((-1, 0), (0, -1), (Q(-3, 5), Q(4, 5)))
QUERIES = ((Q(-4, 5), Q(3, 5)), (Q(5, 13), Q(-12, 13)), (Q(-3, 5), Q(-4, 5)))


class Row(NamedTuple):
    tool: int
    point: tuple
    target: tuple


def sample(copies):
    """Three tool-specific multiplicities. The two signed targets share a Gram matrix."""
    a, b, c = AXES
    rows = [
        # The extra anchor disagrees with the repeated label on tool zero.
        Row(0, a, (-1, -1)),
        Row(0, b, (1, 1)),
        Row(1, b, (-1, 1)),
        Row(1, c, (-1, -1)),
        Row(2, c, (-1, 1)),
    ]
    for i, n, label in zip(TOOLS, copies, ((1, 1), (-1, 1), (1, -1)), strict=True):
        rows.extend([Row(i, a, label)] * n)
        rows.append(Row(i, PRIVATE[i], (label[1], -label[0])))
    return rows


def kernel(x, y):
    return (Q(1 + sum(a * b for a, b in zip(x, y, strict=True)), 2)) ** 2


def distance_kernel(x, y):
    # Independent unit-sphere form for compressed fits.
    return (1 - Q(sum((a - b) ** 2 for a, b in zip(x, y, strict=True)), 4)) ** 2


def full(rows, ridge=RIDGE):
    """All examples, including conflicting duplicates. Integer Bareiss elimination."""
    n = len(rows)
    p = len(rows[0].target)
    aug = [
        [kernel(x.point, y.point) + ridge * (i == j) for j, y in enumerate(rows)]
        + list(x.target)
        for i, x in enumerate(rows)
    ]
    scale = lcm(*(v.denominator for row in aug for v in row))
    a = [[int(v * scale) for v in row] for row in aug]
    last = 1
    for i in range(n - 1):
        pivot = a[i][i]
        if pivot <= 0:
            raise ArithmeticError("Non-positive pivot")
        for j in range(i + 1, n):
            for k in range(i + 1, n + p):
                value, r = divmod(pivot * a[j][k] - a[j][i] * a[i][k], last)
                if r:
                    raise ArithmeticError("Non-exact elimination")
                a[j][k] = value
            a[j][i] = 0
        last = pivot
    w = [[Q(0)] * p for _ in rows]
    for i in reversed(range(n)):
        for k in range(p):
            tail = sum(a[i][j] * w[j][k] for j in range(i + 1, n))
            w[i][k] = Q(a[i][n + k] - tail, a[i][i])
    return tuple((row.point, tuple(v)) for row, v in zip(rows, w, strict=True))


def group(rows):
    groups = defaultdict(list)
    for row in rows:
        if sum(v * v for v in row.point) != 1:
            raise ValueError("Only unit inputs are admissible")
        groups[row.point].append(row)
    return dict(groups)


def means(rows):
    return [
        Q(sum(column), len(rows))
        for column in zip(*(r.target for r in rows), strict=True)
    ]


def compressed(groups, ridge=RIDGE, *, inverse=True, source=None):
    """Independent rational Gauss-Jordan solve on training-only basis vectors.

    The deliberately contaminated control takes only the means from the
    full groups. Its basis and counts remain those of the retained tools.
    """
    if source is None:
        source = groups
    n = len(groups)
    a = []
    for i, (x, items) in enumerate(groups.items()):
        row = [distance_kernel(x, y) for y in groups]
        row[i] += Q(ridge, len(items) if inverse else 1)
        a.append(row + means(source[x]))
    for i in range(n):
        pivot = a[i][i]
        if pivot <= 0:
            raise ArithmeticError("Non-positive reduced pivot")
        a[i] = [v / pivot for v in a[i]]
        for j in range(n):
            if j != i:
                factor = a[j][i]
                a[j] = [v - factor * u for v, u in zip(a[j], a[i], strict=True)]
    return tuple((x, tuple(row[n:])) for x, row in zip(groups, a, strict=True))


def predict(model, q, kernel_fn=kernel):
    y = [Q(0)] * len(model[0][1])
    for x, w in model:
        value = kernel_fn(x, q)
        for i, v in enumerate(w):
            y[i] += value * v
    return tuple(y)


def summed(model):
    sums = {}
    for point, weights in model:
        if point in sums:
            weights = tuple(x + y for x, y in zip(sums[point], weights, strict=True))
        sums[point] = weights
    return sums


def check(copies, exclude):
    data = sample(copies)
    train = [r for r in data if r.tool != exclude]
    held = [r for r in data if r.tool == exclude]
    groups = group(train)
    if set(QUERIES).intersection(r.point for r in data) or any(
        sum(t * t for t in x) != 1 for x in QUERIES
    ):
        raise ArithmeticError("Expected separate unit queries")
    raw = full(train)
    reduced = compressed(groups)
    if summed(raw) != dict(reduced):
        raise ArithmeticError("Grouped coefficients disagree")
    alternatives = {"plain": compressed(groups, inverse=False)}
    if held:
        alternatives["mixed"] = compressed(groups, source=group(data))
    width = len(train[0].point)
    outputs = len(train[0].target)
    counts = {
        "fits": 1,
        "fullBasis": len(raw),
        "reducedBasis": len(reduced),
        "fullCoefficients": len(raw) * outputs,
        "reducedCoefficients": len(reduced) * outputs,
        "fullBasisScalars": len(raw) * width,
        "reducedBasisScalars": len(reduced) * width,
        "conflictGroups": sum(len({r.target for r in g}) > 1 for g in groups.values()),
        "sharedGroups": sum(len({r.tool for r in g}) > 1 for g in groups.values()),
        "coefficientChecks": len(reduced) * outputs,
        "mismatches": 0,
    }
    examples = {}
    for kind, points in (
        ("Train", [r.point for r in train]),
        ("Held", [r.point for r in held]),
        ("Query", QUERIES),
    ):
        counts[kind.lower() + "Rows"] = len(points)
        for name in alternatives:
            counts[name + kind] = 0
            counts[name + kind + "Sign"] = 0
        for i, x in enumerate(points):
            expected = predict(raw, x)
            if predict(reduced, x, distance_kernel) != expected:
                raise ArithmeticError("Prediction mismatch")
            if kind == "Train" and any(
                v + RIDGE * alpha != y
                for v, alpha, y in zip(
                    expected, raw[i][1], train[i].target, strict=True
                )
            ):
                raise ArithmeticError("Full normal-equation residual")
            for name, model in alternatives.items():
                got = predict(model, x, distance_kernel)
                if got != expected:
                    counts[name + kind] += 1
                    flipped = any(
                        (a > 0) != (b > 0) for a, b in zip(expected, got, strict=True)
                    )
                    counts[name + kind + "Sign"] += int(flipped)
                    if kind == "Query" and (
                        name not in examples
                        or (flipped and not examples[name]["signChange"])
                    ):
                        examples[name] = {
                            "copies": copies,
                            "excluded": exclude,
                            "point": x,
                            "full": expected,
                            "control": got,
                            "signChange": flipped,
                        }
    counts["predictionChecks"] = outputs * (len(data) + len(QUERIES))
    for name in alternatives:
        counts[name + "MismatchFits"] = int(
            any(counts[name + k] for k in ("Train", "Held", "Query"))
        )
    return {"copies": copies, "excluded": exclude, **counts}, examples


def study():
    rows = []
    witnesses = {}
    totals = Counter()
    holdouts = Counter()
    for copies in product((1, 2, 3), repeat=3):
        for exclude in (None, *TOOLS):
            row, examples = check(copies, exclude)
            rows.append(row)
            metrics = {k: v for k, v in row.items() if k not in ("copies", "excluded")}
            totals.update(metrics)
            if exclude is not None:
                holdouts.update(metrics)
            for name, case in examples.items():
                if name not in witnesses or (
                    case["signChange"] and not witnesses[name]["signChange"]
                ):
                    witnesses[name] = case
    if (
        len(rows) != 108
        or holdouts["fits"] != 81
        or set(witnesses) != {"plain", "mixed"}
    ):
        raise ArithmeticError("Incomplete comparisons")
    return {
        "summary": dict(totals),
        "holdouts": dict(holdouts),
        "counterexamples": witnesses,
        "rows": rows,
        "ridge": RIDGE,
        "queries": QUERIES,
        "notes": [
            "Each count triple is the number of copies of a tool-specific anchor target. An extra conflicting anchor observation is always present on tool zero.",
            "Excluded null denotes the full fit. Every other fit removes the indicated tool before grouping.",
            "Both target columns are compared exactly. Control mismatch counts are rows with any mismatch. Sign uses strict positivity.",
            "plain uses mean targets with constant ridge. mixed leaks only the means of shared groups from the excluded tool and applies only to holdouts.",
            "Basis and coefficient counts are summed over fits. They exclude retained evidence, fitting workspace and model state. No time or RSS measurement.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))

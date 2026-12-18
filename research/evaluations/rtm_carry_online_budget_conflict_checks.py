"""R3568. Verify certificates by rational box optimality and corner scores."""

import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_minimax as solver


def value(row, x, y):
    return row[0] + row[1] * x + row[2] * y - row[3] * x * x - row[4] * y * y


def verify(doc):
    x, y = map(Q, doc["rates"])
    weights = list(map(Q, doc["weights"]))
    assert 0 <= x <= 1 and 0 <= y <= 1 and min(weights) >= 0 and sum(weights) == 1
    rows = [[Q(z) for z in row] for row in doc["coefficients"]]
    assert len(rows) == 3 and all(len(row) == 5 and min(row[-2:]) >= 0 for row in rows)
    vals = [value(row, x, y) for row in rows]
    for j, t in enumerate((x, y), 1):
        derivative = sum(
            w * (r[j] - 2 * r[j + 2] * t) for w, r in zip(weights, rows, strict=True)
        )
        assert (
            (t == 0 and derivative <= 0)
            or (t == 1 and derivative >= 0)
            or derivative == 0
        )
    bounds = list(map(Q, doc["bounds"]))
    assert bounds == [min(vals), sum(w * v for w, v in zip(weights, vals, strict=True))]
    assert list(map(float, bounds)) == [doc["lower"], doc["upper"]]
    assert doc["excluded"] == (bounds[1] <= 0)
    assert bounds[1] - bounds[0] < Q(1, 10**14)
    return rows


def check():
    for example, known in [
        ([[0.0, 1.0, 1.0, 1.0, 1.0]] * 3, Q(1, 2)),
        (
            [
                [0.0, 1.0, 0.0, 1.0, 0.0],
                [0.5, 0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            Q(1, 4),
        ),
        ([[0.0, 0.0, 0.0, 0.0, 0.0]] * 3, Q(0)),
    ]:
        certificate = solver.certificate(np.array(example))
        verify(certificate)
        assert certificate["lower"] - 1e-14 <= known <= certificate["upper"] + 1e-14
    report = json.loads(
        Path("research/results/rtm-autoresearch-3568-conflict.json").read_text()
    )
    checks = []
    for panel, arm in report["certificates"].items():
        for k, method in enumerate(report["methods"]):
            rows = verify(arm[method])
            for n, row in zip(("3086", "3246", "3456"), rows, strict=True):
                trial = report["trials"][n]
                reduced = n == "3456" and panel == "omitted"
                ref = trial["omitted" if reduced else "mean"]
                cutoff = trial["omittedCutoff" if reduced else "cutoff"]
                for i, (x, y) in enumerate(((1, 1), (0, 1), (1, 0), (0, 0))):
                    checks.append(abs(float(value(row, x, y)) - (ref[i][k] - cutoff)))
    assert len(checks) == 168 and max(checks) < 1e-15
    print(len(checks), max(checks))


if __name__ == "__main__":
    check()

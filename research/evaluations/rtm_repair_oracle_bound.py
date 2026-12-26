"""R6122. Exact necessary feasibility of the paired Brier gate under routing."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_oracle_score as score

data = score.data
PINS = data.PINS
io = data.io
DEST = data.data.file(6122, "oracle-bound")


def certificate(upper):
    """Maximize (n+3)sum(x)^2 - 4n sum(x^2), x<=upper and mean(x)>=.01.

    At fixed positive sum a minimum-norm vector is x_i=min(upper_i,c).
    On each interval of c the objective is quadratic. Its exact maximum
    occurs at an endpoint or stationary point. Empty feasibility uses None.
    """
    g = sorted(F(x) for x in upper)
    n = len(g)
    if n < 2:
        raise ValueError("Need at least two pairs")
    limit = F(n, 100)
    if sum(g) < limit:
        return None
    best = None
    s = q = F(0)
    for i, b in enumerate(g):
        k = n - i
        lo = max(g[i - 1] if i else F(0), (limit - s) / k)
        if lo <= b:
            points = [lo, b]
            denom = 4 * n - (n + 3) * k
            if denom > 0:
                stationary = (n + 3) * s / denom
                if lo <= stationary <= b:
                    points.append(stationary)
            for c in points:
                val = (n + 3) * (s + k * c) ** 2 - 4 * n * (q + k * c * c)
                if best is None or val > best[0]:
                    best = (val, c)
        s += b
        q += b * b
    if best is None:
        raise ArithmeticError("Feasible interval missing")
    return best


def exact(p, y):
    errors = [
        [
            (F(float(x)) - int(t)) ** 2
            for x, t in zip(arm.ravel(), y.ravel(), strict=True)
        ]
        for arm in p
    ]
    controls = [sum(a) / len(a) for a in errors[4:]]
    j = 4 + controls.index(min(controls))
    best = [min(row) for row in zip(*errors[:4], strict=True)]
    gap = [x - m for x, m in zip(errors[j], best, strict=True)]
    upper = [sum(gap[t : t + 4]) / 4 for t in range(0, len(gap), 4)]
    cert = certificate(upper)
    return (
        j,
        float(min(controls)),
        float(sum(best) / len(best)),
        float(sum(upper) / len(upper)),
        cert,
    )


def report():
    v = io.load(data.DEST, PINS[6120])
    p = v["prob"]
    labels = v["target"]
    result = []
    for i in range(4):
        x = p[i] if i < 3 else p.transpose(1, 2, 0, 3, 4).reshape(2, 8, 36, 4)
        y = labels[i] if i < 3 else labels.reshape(36, 4)
        result.append([exact(arms, y) for arms in x])
    out = {}
    for key, fn in (
        ("control", lambda r: r[0]),
        ("direct", lambda r: r[1]),
        ("floor", lambda r: r[2]),
        ("maxGain", lambda r: r[3]),
        ("enough", lambda r: r[4] is not None),
        ("possible", lambda r: r[4] is not None and r[4][0] > 0),
        ("objective", lambda r: str(r[4][0]) if r[4] else "empty"),
        ("cap", lambda r: str(r[4][1]) if r[4] else "empty"),
    ):
        out[key] = np.array([[fn(row) for row in rows] for rows in result])
    return {
        "run": 6122,
        "registration": data.REG,
        "sources": [PINS[6120], PINS[6121]],
        "layout": "Three held cohorts then pooled, by model. Controls indexed in original arms. Rational certificate for a relaxed necessary condition only. False rules out this routing class on this sample. True is not evidence for a deployable rule.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

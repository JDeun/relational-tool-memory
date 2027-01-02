"""ROSE. Separate sampling error from misspecified mixture weights."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_lily as l

ARMS = ((0, 0), (0, 1), (1, 0), (1, 1))
WEIGHTS = tuple(Q(k, 4) for k in (9, -3, -3, 1))
BUDGETS = (64, 256, 1024)


def correlations(dist, p):
    if not 0 <= p <= 1:
        raise ValueError("invalid mixing")
    coefficients = (p, 1 - p)

    def mean(a, x, y):
        return coefficients[a] * x + (1 - coefficients[a]) * y

    return tuple(
        sum(prob * mean(i, t, s) * mean(j, u, v) for (t, s, u, v), prob in dist.items())
        for i, j in ARMS
    )


def risk(c, truth, n, optimal):
    if n <= 0 or n % 16:
        raise ValueError("choose complete blocks")
    sizes = tuple(int(n * abs(k) / 4) if optimal else n // 4 for k in WEIGHTS)
    mean = sum(k * x for k, x in zip(WEIGHTS, c, strict=True))
    variance = sum(
        k * k * (1 - m * m) / b for k, m, b in zip(WEIGHTS, c, sizes, strict=True)
    )
    if sum(sizes) != n or variance > Q(16 if optimal else 25, n):
        raise ArithmeticError("budget or bound violated")
    return {
        "n": sizes,
        "mean": mean,
        "bias": mean - truth,
        "var": variance,
        "mse": variance + (mean - truth) ** 2,
    }


def audit():
    rows = []
    for name, dist in l.worlds().items():
        r = l.moments(dist)[0][0]
        for p in (Q(3, 4), Q(11, 16)):
            c = correlations(dist, p)
            for n in BUDGETS:
                for best in (False, True):
                    out = risk(c, r, n, best)
                    if p == Q(3, 4) and out["bias"]:
                        raise ArithmeticError("biased known sensor")
                    if name == "independent" and out["var"] != Q(16 if best else 25, n):
                        raise ArithmeticError("not sharp")
                    rows.append(
                        {"world": name, "true": r, "p": p, "weighted": best, **out}
                    )
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(), default=str, sort_keys=True, separators=(",", ":")))

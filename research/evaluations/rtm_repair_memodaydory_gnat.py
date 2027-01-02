"""GNAT. Exact rank witness for an unnormalized linear likelihood realization."""

import json
from fractions import Fraction as Q

RATES = (Q(1, 100), Q(1, 25), Q(1, 7), Q(2, 5))
B = Q(2, 5)


def sequence(rates, b, n):
    state = [(Q(1, len(rates)), Q()) for _ in rates]
    values = []
    for _ in range(n):
        values.append(sum(w for w, _ in state))
        state = [
            (w + b * s, (1 - 2 * h) * (s + b * w))
            for (w, s), h in zip(state, rates, strict=True)
        ]
    return values


def elimination(matrix):
    # Exact Gaussian elimination. Include pivots to audit the determinant.
    a = [list(map(Q, row)) for row in matrix]
    columns = len(a[0])
    i = 0
    parity = 1
    pivots = []
    for j in range(columns):
        p = next((k for k in range(i, len(a)) if a[k][j]), None)
        if p is None:
            continue
        if p != i:
            a[p], a[i] = a[i], a[p]
            parity *= -1
        pivot = a[i][j]
        pivots.append(pivot)
        for k in range(i + 1, len(a)):
            factor = a[k][j] / pivot
            for r in range(j, columns):
                a[k][r] -= factor * a[i][r]
        i += 1
    det = Q(parity if len(pivots) == columns == len(a) else 0)
    for pivot in pivots:
        det *= pivot
    return {
        "rank": len(pivots),
        "determinant": str(det),
        "pivots": list(map(str, pivots)),
    }


def witness(rates, b=B):
    seq = sequence(rates, b, 17)
    return {n: elimination([seq[i : i + n] for i in range(n)]) for n in (8, 9)}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "four": witness(RATES),
                "two": witness(RATES[:2] * 2),
                "one": witness(RATES[:1] * 4),
                "neutral": witness(RATES, Q()),
            },
            sort_keys=True,
        )
    )

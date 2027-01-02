"""Attainable upper bound for a single fixed direction of logit correction."""

import json
from itertools import product

SIG = (-1, 1)
X = list(product(SIG, repeat=2))


def bound(direction):
    # Each x gets at least one possible success using b(x)=x. To obtain
    # both labels, the score difference must lie strictly in orthant x.
    return 4 + sum(
        any(all(x[i] * step * direction[i] > 0 for i in range(2)) for step in SIG)
        for x in X
    )


def study():
    ceiling = [bound(u) for u in product((-1, 0, 1), repeat=2)]
    exact = direct = add = 0
    for x, r in product(X, SIG):
        truth = tuple(r * a for a in x)
        layer = tuple(
            sum((r if i == j else 0) * x[j] for j in range(2)) for i in range(2)
        )
        alpha = (r - 1) * x[0]
        rank = tuple(1 if a + alpha >= 0 else -1 for a in x)
        exact += layer == truth
        direct += tuple(a * r for a in x) == truth
        add += rank == truth
    assert add == max(ceiling)
    return {"layer": exact, "direct": direct, "rank": add, "bounds": ceiling}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

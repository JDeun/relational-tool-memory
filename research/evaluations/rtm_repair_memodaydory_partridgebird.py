"""When a posterior mean is sufficient for a single transfer and fails on reuse."""

import json
from functools import cache

import rtm_repair_memodaydory_bellfinch as b
from rtm_repair_memodaydory_bellfinch import HALF, Q

QSET = (Q(0), HALF, Q(1))
N = 12
PRICE = Q(28, 64)


def hit(q):
    return b.prob(b.cal(q))


def average(w, x):
    return sum(p * v for p, v in zip(w, x, strict=True))


def posterior(n, k):
    a = [hit(q) ** k * (1 - hit(q)) ** (n - k) for q in QSET]
    return tuple(v / sum(a) for v in a)


@cache
def site(n, k):
    w = posterior(n, k)
    q = average(w, QSET)
    conditional = [b.run(6, x, q)["loss"] for x in QSET]
    value = b.run(6, q)["loss"]
    informed = average(w, [b.run(6, x)["loss"] for x in QSET])
    assert average(w, conditional) == value >= informed
    return q, value, conditional, hit(q), informed


def agreement(w):
    return average(w, [b.cal(t) ** 2 + (1 - b.cal(t)) ** 2 for t in QSET])


def study():
    rows = []
    for n in range(N + 1):
        for k in range(n + 1):
            q, v, _, prob, oracle = site(n, k)
            rows.append(
                {"n": n, "k": k, "mean": q, "loss": v, "prob": prob, "oracle": oracle}
            )
    probs = [agreement(w) for w in ((HALF, 0, HALF), (0, 1, 0))]
    return {"rows": rows, "two": probs}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

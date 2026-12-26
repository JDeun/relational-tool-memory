"""CHIA. Compile two independent retention estimates into downstream action rules."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_rice as r

N = 128


@cache
def belief(j, n=N):
    if not isinstance(j, int) or not 0 <= j <= n:
        raise ValueError("invalid number of matches")
    weights = [(16 + i) ** j * (16 - i) ** (n - j) for i in range(5)]
    return Q(sum(i * w for i, w in enumerate(weights)), 4 * sum(weights))


def law(i, j):
    return belief(i), Q(1, 2), belief(j)


def compile_book():
    book = {r.policy((Q(1, 2),) * 3): 0}
    table = []
    for i in range(N + 1):
        row = []
        for j in range(N + 1):
            par = r.vector(law(i, j))
            plan = tuple(r.decide(r.masses(par, r.setup(*q))) for q in r.QUESTIONS)
            row.append(book.setdefault(plan, len(book)))
        table.append(row)
    used = set().union(*map(set, table))
    return {
        "book": list(book),
        "used": sorted(used),
        "indices": table,
        "beliefs": [belief(k) for k in range(N + 1)],
        "n": N,
    }


if __name__ == "__main__":
    print(
        json.dumps(compile_book(), default=str, sort_keys=True, separators=(",", ":"))
    )

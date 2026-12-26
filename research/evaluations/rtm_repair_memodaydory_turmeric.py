"""TURMERIC. Learn signed roles and pool aligned observations across truth strata."""

import json
import sys
from fractions import Fraction
from itertools import permutations

import rtm_repair_memodaydory_cumin as cumin

# CUMIN records trial count followed by positive counts for A,B,C,U,M,Z0,Z1,Z2.
COLUMNS = (1, 2, 3, 4, 6, 7, 8)
ROLES = range(3)


def alignment(stats: cumin.Stats) -> tuple[list[int], list[int]]:
    """Use sums of sign products. Each candidate role has the same sample size."""
    correlations = [[0] * 3 for _ in COLUMNS]
    for (x, y, link, _, _), index in cumin.CELLS.items():
        cell = stats[index]
        for j, col in enumerate(COLUMNS):
            if j >= 4 and link == 1:
                continue
            signed = 2 * cell[col] - cell[0]
            for role, target in enumerate((x, y, x * y)):
                correlations[j][role] += signed * target

    # Both permutations and individual roles iterate in lexical tie order.
    first = max(
        permutations(ROLES),
        key=lambda order: sum(
            abs(correlations[j][role]) for j, role in enumerate(order)
        ),
    )
    roles = list(first)
    for corr in correlations[3:]:
        roles.append(max(ROLES, key=lambda r: abs(corr[r])))
    signs = [1 if correlations[j][role] >= 0 else -1 for j, role in enumerate(roles)]
    return roles, signs


def record(counts: list[int], cell: list[int], col: int, desired: int) -> None:
    counts[0] += cell[col] if desired == 1 else cell[0] - cell[col]
    counts[1] += cell[0]


def rate(counts: list[int]) -> str:
    matches, total = counts
    return str(Fraction(2 * matches + 1, 2 * (total + 1)))


def fit(device: dict) -> dict:
    stats = cumin.count(device["rows"])
    inferred = cumin.infer(stats)
    port, cause = inferred["port"], inferred["cause"]
    roles, signs = alignment(stats)
    base = [[0, 0] for _ in COLUMNS]
    marker = [0, 0]
    linked = [[[0, 0] for _ in range(2)] for _ in range(2)]
    for (x, y, link, command, u), index in cumin.CELLS.items():
        cell = stats[index]
        truth = (x, y, x * y)
        record(marker, cell, 5, link)
        for j, col in enumerate(COLUMNS):
            desired = truth[roles[j]] * signs[j]
            if j < 4 or link == -1:
                record(base[j], cell, col, desired)
            elif j == 4 + port:
                route = int(cause == "forward" and command == -1)
                agrees = int(u * signs[3] == truth[roles[j]])
                record(linked[route][agrees], cell, col, desired)
    if cause == "common":
        linked[1] = linked[0]
    return {
        "seed": device["seed"],
        "repeats": device["repeats"],
        "stats": stats,
        "port": port,
        "cause": cause,
        "roles": roles,
        "signs": signs,
        "rates": list(map(rate, base)),
        "marker": rate(marker),
        "linked": [list(map(rate, row)) for row in linked],
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        print(json.dumps([fit(d) for d in json.load(source)], sort_keys=True))

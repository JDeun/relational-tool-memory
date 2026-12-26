"""CUMIN. Learn the shared port and its response to reversing the wire."""

import json
import sys
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import product
from pathlib import Path

SIGNS = (-1, 1)
CELLS = {key: i for i, key in enumerate(product(SIGNS, repeat=5))}
PORTS = range(3)
Stats = list[list[int]]


def edit(stats: Stats, row: Sequence[int], delta: int) -> None:
    """Insert or retract one source observation in its (X,Y,L,command,U) cell."""
    if delta not in SIGNS or len(row) != 12 or any(v not in SIGNS for v in row):
        raise ValueError("Expected twelve signs and a unit update")
    x, y, link, command = row[:4]
    cell = stats[CELLS[x, y, link, command, row[7]]]
    cell[0] += delta
    for index, value in enumerate(row[4:], start=1):
        if value == 1:
            cell[index] += delta


def count(rows: Iterable[Sequence[int]]) -> Stats:
    """Count trials and positive responses in A,B,C,U,M,Z0,Z1,Z2 order."""
    stats = [[0] * 9 for _ in CELLS]
    for row in rows:
        edit(stats, row, 1)
    return stats


def effects(stats: Stats, link: int, command: int) -> list[Fraction]:
    """Average P(Z+ | U+) minus P(Z+ | U-) equally over the four X,Y strata."""
    result = [Fraction(0) for _ in PORTS]
    for x, y, u in product(SIGNS, repeat=3):
        cell = stats[CELLS[x, y, link, command, u]]
        for port in PORTS:
            # Half a success and half a failure, including in empty cells.
            rate = Fraction(2 * cell[6 + port] + 1, 2 * (cell[0] + 1))
            result[port] += u * rate / 4
    return result


def infer(stats: Stats) -> dict:
    contrasts = {
        condition: {
            "normal": effects(stats, link, 1),
            "flipped": effects(stats, link, -1),
        }
        for condition, link in (("linked", 1), ("unlinked", -1))
    }
    normal = contrasts["linked"]["normal"]
    flipped = contrasts["linked"]["flipped"]
    port = max(PORTS, key=lambda j: abs(normal[j]))
    return {
        "port": port,
        "cause": "forward" if normal[port] * flipped[port] < 0 else "common",
        "effects": {
            condition: {
                route: list(map(str, values)) for route, values in routes.items()
            }
            for condition, routes in contrasts.items()
        },
    }


def fit(device: dict) -> dict:
    stats = count(device["rows"])
    return {"seed": device["seed"], "stats": stats, **infer(stats)}


def main() -> None:
    with Path(sys.argv[1]).open(encoding="utf-8") as source:
        devices = json.load(source)
    print(json.dumps([fit(device) for device in devices], sort_keys=True))


if __name__ == "__main__":
    main()

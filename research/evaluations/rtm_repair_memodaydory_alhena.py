"""ALHENA. Integrate held-out laws over all hidden paths and price the two probes."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product
from math import prod

import rtm_repair_memodaydory_kochab as k
import rtm_repair_memodaydory_zenith as z

USES = (1, 64, 256, 1024)
HORIZONS = ("now", "next")
CONDITIONS = {
    "original": (1, 2, False),
    "rate": (2, 2, False),
    "low": (1, 1, False),
    "high": (1, 3, False),
    "fresh": (1, 2, True),
}
TOTAL = 2 * 2 * 2 * 8**3 * 8**4 * 50**3 * 400


def _slots(s, j, negative, physical, fresh):
    out = [400]
    for i in (1, 2):
        # For a new J, multiply its expectation by eight to keep integer masses.
        mean = 8 * j[i] if physical and not fresh else 8 - 2 * negative
        one = 8 * 43 + 6 * s[i] * mean
        out.extend((400 - one, one))
    return out


def _histories(s, j):
    rows = [1]
    for i in range(3):
        one = 43 + 6 * s[i] * j[i]
        rows = [x * y for x in rows for y in (50 - one, one)]
    return rows


def _law(rate, negative, fresh):
    # Under both rates the uniform initial sign is stationary, so start at time 6.
    values = {h: [[0, 0] for _ in range(40)] for h in HORIZONS}
    signs = tuple(product((1, -1), repeat=4))
    for s in signs:
        path = sum(
            prod(h if u != v else 8 - h for u, v in pairwise(s))
            for h in (rate, 8 - rate)
        )
        for j in signs:
            weight = path * prod(negative if x < 0 else 8 - negative for x in j)
            histories = _histories(s, j)
            for physical in (True, False):
                slots = _slots(s, j, negative, physical, fresh)
                targets = [int(s[t] * (j[t] if physical else 1) < 0) for t in (2, 3)]
                for w, p in enumerate(histories):
                    total = p * weight
                    for slot, q in enumerate(slots):
                        mass = total * q
                        values["now"][5 * w + slot][targets[0]] += mass
                        values["next"][5 * w + slot][targets[1]] += mass
    for table in values.values():
        assert sum(map(sum, table[::5])) == TOTAL
        for i in range(0, 40, 5):
            for offset in (1, 3):
                assert table[i] == list(
                    map(sum, zip(*table[i + offset : i + offset + 2], strict=True))
                )
    assert list(map(sum, values["now"])) == list(map(sum, values["next"]))
    return {h: list(map(tuple, rows)) for h, rows in values.items()}


def laws():
    """Return integer masses of (U,D) at 5 * history + slot, including no probe."""
    return {key: _law(*args) for key, args in CONDITIONS.items()}


def _verify(law, fresh):
    checked = 0
    for probe, first, width in ((None, 0, 1), (6, 1, 2), (7, 3, 2)):
        full = k.distribution(probe, fresh)
        for h in HORIZONS:
            rows = [[0, 0] for _ in range(8 * width)]
            for world in ("P", "R"):
                for idx, (u, d) in enumerate(full[world][h]):
                    suffix = idx % len(rows)
                    rows[suffix][0] += u
                    rows[suffix][1] += d
            denominator = sum(map(sum, rows))
            for i, row in enumerate(rows):
                target = law[h][5 * (i // width) + first + i % width]
                for a, b in zip(row, target, strict=True):
                    assert a * TOTAL == b * denominator
                    checked += 1
    return checked


def _payoff(book, pair):
    u, d = pair
    row = book.raw(Q(u, u + d))
    return (u * row[3] + d * row[7], u * row[0] + d * row[4], max(u, d))


def _choose(values, weight, mass, n):
    if not n:
        return 0
    net = [row[0] for row in values]
    scores = (
        net[0] * n,
        (net[1] + net[2]) * n - weight * mass,
        (net[3] + net[4]) * n - weight * mass,
    )
    return max(range(3), key=scores.__getitem__)


def _score(book, table, n):
    total = net = hits = cause = 0
    counts = [0, 0, 0]
    actions = []
    for i in range(0, len(table), 5):
        weight = sum(table[i])
        total += weight
        values = [_payoff(book, pair) for pair in table[i : i + 5]]
        action = _choose(values, weight, book.mass, n)
        actions.append((0, 7, 8)[action])
        counts[action] += weight
        for slot in ((0,), (1, 2), (3, 4))[action]:
            v, f, c = values[slot]
            net += v
            hits += f
            cause += c
    rate = Q(sum(counts[1:]), total)
    cost = rate / (128 * n) if n else Q(0)
    scale = 128 * book.mass * total
    return {
        "F": Q(hits, scale),
        "cause": Q(cause, total),
        "net": Q(net, scale) - cost,
        "probe": rate,
        "cost_mu": 1_000_000 * cost,
        "actions": actions,
        "prob7": Q(counts[1], total),
        "prob8": Q(counts[2], total),
    }


def _profile(book, table):
    base = _score(book, table, 0)
    rows = {"none": base}
    previous = base["net"]
    for n in USES:
        row = _score(book, table, n)
        assert row["net"] >= previous
        previous = row["net"]
        row["gain_mu"] = 1_000_000 * (previous - base["net"])
        rows[str(n)] = row
    return rows


def study():
    tables = laws()
    verified = {
        name: _verify(tables[name], name == "fresh") for name in ("original", "fresh")
    }
    book = z.compile_book()
    return {
        "checked": verified,
        "laws": {
            name: {h: _profile(book, table) for h, table in case.items()}
            for name, case in tables.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))

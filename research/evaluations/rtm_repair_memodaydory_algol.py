"""ALGOL. Can a noisier record mimic different switching dynamics?"""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_zenith as z


def move(pair, j):
    u, d = pair
    return (4 - j) * u + j * d, j * u + (4 - j) * d


def branch(length, b, j):
    # Keep a single transition probability j/4 throughout the word.
    states = [(1, 1)]
    for time in range(length):
        states = [
            (u * first, d * second)
            for pair in states
            for u, d in [move(pair, j) if time else pair]
            for first, second in ((7 - b, 7 + b), (43 + b, 43 - b))
        ]
    return {
        "now": [(4 * u, 4 * d) for u, d in states],
        "next": [move(pair, j) for pair in states],
    }


def combine(left, right):
    return [(a + c, b + d) for (a, b), (c, d) in zip(left, right, strict=True)]


def laws(length):
    """Integer joint masses for each word (oldest bit high) and U or D."""
    if length < 1:
        raise ValueError("need at least one observation")
    out = {}
    for name, b, j in (("A", 6, 1), ("B", 3, 0)):
        x, y = branch(length, b, j), branch(length, b, 4 - j)
        out[name] = {key: combine(x[key], y[key]) for key in x}
        now, future = (list(map(sum, out[name][k])) for k in ("now", "next"))
        if now != future or sum(now) != 4 * 200**length:
            raise ArithmeticError("word law")
    return out


def score(rows, assumed, book):
    cause = 0
    square = hit = net = Q(0)
    for (u, d), (a, b) in zip(rows, assumed, strict=True):
        q = Q(a, a + b)
        cause += u if a >= b else d
        square += u * (1 - q) ** 2 + d * q**2
        h, c, audit, value = book.evaluate(q, Q(u, u + d))
        if value != h - (1 + c + audit) / 128:
            raise ArithmeticError("F accounting")
        hit += (u + d) * h
        net += (u + d) * value
    total = sum(map(sum, rows))
    return {
        "cause": Q(cause, total),
        "brier": square / total,
        "H": hit / total,
        "net": net / total,
    }


def compare(a, b, book):
    # An equal prior mixes joint laws before conditioning on the word.
    mixed = combine(a, b)
    out = {}
    for name, rows, other in (("A", a, b), ("B", b, a)):
        entry = {
            k: score(rows, belief, book)
            for k, belief in (("own", rows), ("other", other), ("mix", mixed))
        }
        for alt in ("other", "mix"):
            if (
                entry[alt]["cause"] > entry["own"]["cause"]
                or entry[alt]["brier"] < entry["own"]["brier"]
                or entry[alt]["net"] > entry["own"]["net"]
            ):
                raise ArithmeticError("optimality")
        out[name] = entry
    # Compare distance from the uninformative prior on the same words.
    mass = {"A": 0, "B": 0, "tie": 0}
    for (u, d), (s, t) in zip(a, b, strict=True):
        gap = abs(u - d) * (s + t) - abs(s - t) * (u + d)
        mass["A" if gap > 0 else "B" if gap < 0 else "tie"] += u + d + s + t
    out["stronger"] = {k: Q(v, sum(mass.values())) for k, v in mass.items()}
    return out


def distance(a, b):
    pairs = list(zip(map(sum, a), map(sum, b), strict=True))
    total = sum(x + y for x, y in pairs)
    tv = Q(sum(abs(x - y) for x, y in pairs), total)
    correct = Q(sum(max(x, y) for x, y in pairs), total)
    if correct != (1 + tv) / 2:
        raise ArithmeticError("classification")
    return tv, correct


def study():
    book = z.compile_book()
    grid = []
    for length in range(1, 9):
        law = laws(length)
        a, b = law["A"], law["B"]
        tv, correct = distance(a["now"], b["now"])
        grid.append(
            {
                "length": length,
                "tv": tv,
                "explanation": correct,
                **{k: compare(a[k], b[k], book) for k in ("now", "next")},
            }
        )
    return {
        "last_equal": max(row["length"] for row in grid if not row["tv"]),
        "grid": grid,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, allow_nan=False))

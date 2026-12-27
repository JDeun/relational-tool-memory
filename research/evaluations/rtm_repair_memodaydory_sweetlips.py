"""SWEETLIPS. Cellwise recovery outside the support of a table prior."""

import json
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import comb

INPUTS = tuple(product((-1, 1), repeat=2))
WIRING = tuple(product((0, 1), repeat=3))
EVENTS = tuple(product(range(8), (-1, 1)))
CLASSES = ("old", "shared", "exception", "other")


def table(bits, shared):
    r, a, b = bits
    t = r if shared else 1 - r
    return tuple(
        out for x in INPUTS for out in ((1 - 2 * a) * x[r], (1 - 2 * b) * x[t])
    )


OLD = tuple(table(bits, False) for bits in WIRING)
SHARED = tuple(table(bits, True) for bits in WIRING)
LIK = tuple(tuple(7 if h[cell] == sign else 1 for h in OLD) for cell, sign in EVENTS)


def categories():
    family = {}
    for kind, group in (("old", OLD), ("shared", SHARED)):
        if len(set(group)) != 8 or set(group).intersection(family):
            raise ArithmeticError("wiring classes")
        family.update(dict.fromkeys(group, kind))
    for h in OLD:
        for i in range(8):
            changed = h[:i] + (-h[i],) + h[i + 1 :]
            if family.setdefault(changed, "exception") != "exception":
                raise ArithmeticError("one-cell overlap")
    return {h: family.get(h, "other") for h in product((-1, 1), repeat=8)}


CLASS = categories()


def evidence(events):
    """Independent errors. The common denominator 8**len(events) cancels."""
    w = [1] * 8
    for e in events:
        for i, lik in enumerate(LIK[e]):
            w[i] *= lik
    return tuple(w)


def totals(weights):
    """Signed cell sums via four effective coefficients, retaining integer scale."""
    a, b, c, d, e, f, g, h = weights
    a0, a1 = a + b - c - d, e + f - g - h
    b0, b1 = e - f + g - h, a - b + c - d
    first, second = -a0 - a1, -b0 - b1
    third, fourth = -a0 + a1, -b0 + b1
    return (first, second, third, fourth, -third, -fourth, -first, -second)


def check(weights, values):
    literal = tuple(
        sum(w * y for w, y in zip(weights, cell, strict=True))
        for cell in zip(*OLD, strict=True)
    )
    if literal != values:
        raise ArithmeticError("signed sums")


def positive(values):
    return tuple(1 if v >= 0 else -1 for v in values)


class Bucket:
    def __init__(self):
        self.reached = set()
        self.accepted = 0
        self.shared = 0

    def add(self, answer, kind):
        self.accepted += 1
        self.reached.add(answer)
        self.shared += int(kind == "shared")

    def report(self):
        return {
            "accepted": self.accepted,
            "shared_cases": self.shared,
            "distinct": len(self.reached),
            "by_class": {k: sum(CLASS[h] == k for h in self.reached) for k in CLASSES},
        }


def witness(items, weights, values, margin):
    answer = positive(values)
    check(weights, values)
    if CLASS[answer] != "shared" or answer in OLD or 0 in values:
        raise ArithmeticError("invalid strict witness")
    return {
        "length": len(items),
        "items": items,
        "weights": weights,
        "total_weight": sum(weights),
        "signed_totals": values,
        "answer": answer,
        "min_absolute_margin": str(margin),
        "mass_of_answer_table": "0",
    }


class Reach:
    """All strict votes also count as positive-tie votes.

    Ties at x and -x are both positive, so no tied vote can equal an odd
    shared-source table. Strict and inclusive shared witnesses coincide.
    """

    def __init__(self):
        self.levels = {}
        self.total = {"strict": Bucket(), "positive": Bucket()}
        self.shortest = None
        self.highest = None
        self.per_table = {}

    def add(self, items, weights):
        length = len(items)
        if length not in self.levels:
            self.levels[length] = {"strict": Bucket(), "positive": Bucket()}
        level = self.levels[length]
        values = totals(weights)
        answer = positive(values)
        kind = CLASS[answer]
        level["positive"].add(answer, kind)
        self.total["positive"].add(answer, kind)
        if 0 in values:
            if kind in ("old", "shared"):
                raise ArithmeticError("tied table cannot be odd")
            return
        level["strict"].add(answer, kind)
        self.total["strict"].add(answer, kind)
        if kind != "shared":
            return
        margin = F(min(map(abs, values)), sum(weights))
        if margin > F(1, 2):
            raise ArithmeticError("shared margin bound")
        if self.shortest is None or length < self.shortest["length"]:
            self.shortest = witness(items, weights, values, margin)
        if self.highest is None or margin > F(self.highest["min_absolute_margin"]):
            self.highest = witness(items, weights, values, margin)
        if answer not in self.per_table:
            self.per_table[answer] = (length, margin)
        else:
            n, m = self.per_table[answer]
            self.per_table[answer] = (min(n, length), max(m, margin))

    def report(self, alphabet):
        levels = {}
        for n, pair in sorted(self.levels.items()):
            count = comb(alphabet + n - 1, n)
            if (
                pair["positive"].accepted != count
                or pair["positive"].shared != pair["strict"].shared
            ):
                raise ArithmeticError("multiset count or strict witnesses")
            levels[str(n)] = {
                "multisets": count,
                "ties": count - pair["strict"].accepted,
                **{key: v.report() for key, v in pair.items()},
            }
        return {
            "lengths": levels,
            "union": {key: v.report() for key, v in self.total.items()},
            "strict_shared_shortest": self.shortest,
            "strict_shared_best_margin": self.highest,
            "shared_by_table": [
                {"answer": answer, "min_length": n, "max_min_absolute_margin": str(m)}
                for answer, (n, m) in sorted(self.per_table.items())
            ],
        }


def study():
    votes = Reach()
    for length in range(1, 9):
        for cards in combinations_with_replacement(range(8), length):
            votes.add(cards, tuple(cards.count(i) for i in range(8)))
    uniform, weighted = Reach(), Reach()
    for length in range(7):
        for history in combinations_with_replacement(range(16), length):
            w = evidence(history)
            uniform.add(history, w)
            weighted.add(history, tuple((i + 1) * v for i, v in enumerate(w)))
    return {
        "votes": votes.report(8),
        "uniform": uniform.report(16),
        "weighted": weighted.report(16),
        "inputs": INPUTS,
        "wiring_r_a_b": WIRING,
        "old_tables": OLD,
        "event_cell_sign": EVENTS,
        "class_sizes": {k: sum(v == k for v in CLASS.values()) for k in CLASSES},
        "margin_proof": "For one sensor let c,d be its normalized coefficients on the shared source and the other input. A strict shared sign requires |c|>|d| and has worst margin |c|-|d|. Each old table routes the shared source to exactly one sensor, so the two |c| sum to at most one. The smaller margin is at most 1/2. Opposite inputs give opposite signed sums. Ties made positive violate oddness and cannot yield an old or shared table.",
        "note": "Input pairs are listed in order, with sensors 0 and 1 interleaved. A flip bit 1 negates a sign. Witness items are zero-based old table indices for votes and event indices for posterior histories. Uniform and 1..8 priors support the old tables only. All shared witnesses therefore have zero whole-table posterior mass. A multiset counts once, without weighting by observation probability or order. Unions deduplicate tables across lengths. Margin divides the smallest absolute signed sum by total weight. Witness ties use earliest length then lexicographic order.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))

"""PLAICE. Jointly optimize the first paid action and a finite memory alphabet."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from typing import NamedTuple

SIGNS = (-1, 1)
CONTEXTS = tuple(product(SIGNS, repeat=3))
PAIRS = tuple(product(SIGNS, repeat=2))
FULL = (1 << len(CONTEXTS)) - 1
DEN = 32 * len(CONTEXTS) * 2
BITS = (0, 1, 2)
FEES = range(17)


class Wire(NamedTuple):
    h: int
    s: int
    t: int
    d: int


REFERENCE = Wire(1, 1, 1, 0)


def hit_units(wire, context, a, pair):
    """Sum over both reports. One unit here contributes 1/512 unconditionally."""
    x, w, c = context
    u = wire.h * c * a
    return sum(
        18 + 2 * u + (8 + 2 * u) * b * (a**wire.d) * v
        for b, v in zip(pair, (wire.s * x, wire.t * w), strict=True)
    )


def books(bits):
    # A stored index can choose one pair, never a different index for each z.
    return tuple(
        indices
        for size in range(1, 2**bits + 1)
        for indices in combinations(range(len(PAIRS)), size)
    )


def responses(wire, a, bits):
    # For a fixed decoder every context is free to encode its best index.
    matrix = [[hit_units(wire, c, a, p) for p in PAIRS] for c in CONTEXTS]
    return [tuple(max(row[j] for j in code) for row in matrix) for code in books(bits)]


class Outcome(NamedTuple):
    hits: int
    mask: int  # Bit i sends context i to the positive first action.

    def rank(self, fee):
        plus = self.mask.bit_count()
        return self.hits - 2 * fee * plus, self.hits, -plus

    def record(self, fee, baseline):
        n = self.mask.bit_count()
        return {
            "hit": str(Q(self.hits, DEN)),
            "charge": str(Q(2 * fee * n, DEN)),
            "net": str(Q(self.rank(fee)[0], DEN)),
            "positive": str(Q(n, len(CONTEXTS))),
            "plus_mask": self.mask,
            "changed": (self.mask ^ baseline).bit_count(),
        }


def route(minus, plus, fee):
    # First action and memory are chosen before either report sign is seen.
    # A utility tie goes to greater accuracy, then to the negative action.
    hits = mask = 0
    for i, (m, p) in enumerate(zip(minus, plus, strict=True)):
        if p - 2 * fee > m or (p - 2 * fee == m and p > m):
            mask |= 1 << i
            hits += p
        else:
            hits += m
    return Outcome(hits, mask)


def locked_score(minus, plus, mask):
    return sum((plus if mask >> i & 1 else minus)[i] for i in range(len(minus)))


def key(outcome, fee, baseline):
    # For reproducible witnesses among equal registered outcomes, prefer
    # the fewest changes, then the numerically smallest assignment.
    return (*outcome.rank(fee), -(outcome.mask ^ baseline).bit_count(), -outcome.mask)


def partition_scores(wire, a):
    """Independent decoder optimization via partitions of assigned contexts.

    Within a group, the two responses use the signs of the respective sums.
    Splitting a group cannot reduce its optimum. Group labels are immaterial.
    """
    base = []
    for x, w, c in CONTEXTS:
        u = wire.h * c * a
        factor = (8 + 2 * u) * a**wire.d
        base.append((2 * (18 + 2 * u), factor * wire.s * x, factor * wire.t * w))
    single = []
    for group in range(FULL + 1):
        members = [row for i, row in enumerate(base) if group >> i & 1]
        single.append(
            sum(v[0] for v in members)
            + sum(abs(sum(v[j] for v in members)) for j in (1, 2))
        )
    # Two groups of capacity k can represent any partition into <= 2k cells.
    # Require one distinguished member in the left half to avoid duplicates.
    scores = [single]
    for _ in range(2):
        previous = scores[-1]
        current = [0] * (FULL + 1)
        for group in range(1, FULL + 1):
            rest = group & (group - 1)
            right = rest
            best = previous[group]
            while right:
                best = max(best, previous[group ^ right] + previous[right])
                right = (right - 1) & rest
            current[group] = best
        scores.append(current)
    return scores


def boundaries(wire):
    left, right = (partition_scores(wire, a) for a in SIGNS)
    assigned = {
        bits: [
            Outcome(left[bits][FULL ^ mask] + right[bits][mask], mask)
            for mask in range(FULL + 1)
        ]
        for bits in BITS
    }
    decoders = {
        bits: tuple(product(responses(wire, -1, bits), responses(wire, 1, bits)))
        for bits in BITS
    }
    full = tuple(
        tuple(max(hit_units(wire, c, a, p) for p in PAIRS) for c in CONTEXTS)
        for a in SIGNS
    )
    rows = {}
    for fee in FEES:
        baseline = route(*full, fee)
        result = {}
        for bits in BITS:
            best = max(assigned[bits], key=lambda o: key(o, fee, baseline.mask))
            fixed = assigned[bits][baseline.mask]
            by_book = max(
                (route(m, p, fee) for m, p in decoders[bits]),
                key=lambda o: key(o, fee, baseline.mask),
            )
            frozen = max(locked_score(m, p, baseline.mask) for m, p in decoders[bits])
            if by_book != best or frozen != fixed.hits:
                raise ArithmeticError("decoder and group partition disagree")
            if not baseline.rank(fee) >= best.rank(fee) >= fixed.rank(fee):
                raise ArithmeticError("capacity ordering")
            if bits == 2 and (baseline != best or best != fixed):
                raise ArithmeticError("unrestricted decoder mismatch")
            result[bits] = (fixed, best)
        rows[fee] = result
    return rows


def signature(rows):
    # Relabeling signs can permute the set of contexts, not the frontier.
    return tuple(
        (entry.rank(fee), (entry.mask ^ row[2][1].mask).bit_count())
        for fee, row in rows.items()
        for bits in BITS
        for entry in row[bits]
    )


def audit():
    base = boundaries(REFERENCE)
    expected = signature(base)
    checked = 0
    for signs in product(SIGNS, SIGNS, SIGNS, (0, 1)):
        wire = Wire(*signs)
        if wire != REFERENCE and signature(boundaries(wire)) != expected:
            raise ArithmeticError("frontier depends on wiring")
        checked += 1
    records = []
    for fee, row in base.items():
        top = row[2][1]
        by_bits = {}
        for bits, (fixed, best) in row.items():
            by_bits[bits] = {
                "locked": fixed.record(fee, top.mask),
                "joint": best.record(fee, top.mask),
                "net_recovered": str(Q(best.rank(fee)[0] - fixed.rank(fee)[0], DEN)),
                "net_gap": str(Q(top.rank(fee)[0] - best.rank(fee)[0], DEN)),
            }
        records.append({"fee_units": fee, "fee": str(Q(fee, 32)), "bits": by_bits})
    return {
        "rows": records,
        "contexts": CONTEXTS,
        "wires": checked,
        "assignments": FULL + 1,
        "book_pairs": {b: len(books(b)) ** 2 for b in BITS},
        "one_bit_strict_gap": [
            f for f, r in base.items() if r[1][1].rank(f)[0] < r[2][1].rank(f)[0]
        ],
        "joint_strict_gain": {
            b: [f for f, r in base.items() if r[b][1].rank(f)[0] > r[b][0].rank(f)[0]]
            for b in BITS
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))

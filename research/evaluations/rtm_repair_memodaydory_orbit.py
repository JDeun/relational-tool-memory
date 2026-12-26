"""ORBIT. Exact indexed correction costs for three ordered two-cause filters."""

import json
from fractions import Fraction as Q
from itertools import product


def factor(u, d):
    # Row convention. The common denominator (16 * 50) cancels in the posterior.
    return 15 * u, d, u, 15 * d


FACTORS = (factor(1, 13), factor(49, 37))
METHODS = ("replay", "prefix", "tree")
BLOCK = "11101111"


def read(matrix):
    """Uniform row (1, 1) contracted by additions, including on the first step."""
    a, b, c, d = matrix
    return a + c, b + d


def advance(row, matrix):
    u, v = row
    a, b, c, d = matrix
    return u * a + v * c, u * b + v * d


def combine(left, right):
    return advance(left[:2], right) + advance(left[2:], right)


def payload(rows):
    return sum(v.bit_length() for row in rows for v in row)


class Filters:
    """Independent caches, with the same observations and fixed factors."""

    def __init__(self, bits):
        n = len(bits)
        if n < 2 or n & (n - 1) or any(b not in (0, 1) for b in bits):
            raise ValueError("expected a power of two >= 2 audit bits")
        self.bits = list(bits)
        self.prefix = [None] * n
        # Logical indices 1..n-1 are internal nodes. Leaves need only the bits.
        self.tree = [None] * (n - 1)
        self.initial_cost = self.update(None)

    def node(self, j):
        n = len(self.bits)
        if j < n:
            return self.tree[j - 1]
        return FACTORS[self.bits[j - n]]

    def ancestors(self, i):
        n = len(self.bits)
        if i is None:
            yield from range(n - 1, 0, -1)
        else:
            j = n + i
            while j > 1:
                j //= 2
                yield j

    def update(self, i):
        # Each path reads from the bits and its own cache only.
        n = len(self.bits)
        self.replay = read(FACTORS[self.bits[0]])
        for j in range(1, n):
            self.replay = advance(self.replay, FACTORS[self.bits[j]])

        start = i
        if i is None or i == 0:
            self.prefix[0] = read(FACTORS[self.bits[0]])
            start = 1
        for j in range(start, n):
            self.prefix[j] = advance(self.prefix[j - 1], FACTORS[self.bits[j]])

        matrices = 0
        for j in self.ancestors(i):
            self.tree[j - 1] = combine(self.node(2 * j), self.node(2 * j + 1))
            matrices += 1
        if not self.replay == self.prefix[-1] == read(self.tree[0]):
            raise ArithmeticError("unnormalized cause masses disagree")
        return 4 * (n - 1), 4 * (n - start), 8 * matrices

    def flip(self, i):
        if not 0 <= i < len(self.bits):
            raise IndexError(i)
        self.bits[i] ^= 1
        return self.update(i)

    def snapshot(self):
        # Verification only. The filters do not read these snapshots.
        return tuple(self.bits), self.replay, tuple(self.prefix), tuple(self.tree)

    def storage(self):
        return payload([self.replay]), payload(self.prefix), payload(self.tree)


def round_trip(bits, i):
    filters = Filters(bits)
    original = filters.snapshot()
    before = filters.storage()
    edit = filters.flip(i)
    changed = filters.snapshot()
    if changed[0] != tuple(b ^ (j == i) for j, b in enumerate(bits)):
        raise ArithmeticError("wrong edit position")
    after = filters.storage()
    undo = filters.flip(i)
    if original != filters.snapshot():
        raise ArithmeticError("undo lost cache contents")
    redo = filters.flip(i)
    if changed != filters.snapshot() or edit != undo or edit != redo:
        raise ArithmeticError("reapplication failed")
    return filters.initial_cost, edit, before, after


def spread(values):
    return {
        "min": min(values),
        "mean": Q(sum(values), len(values)),
        "max": max(values),
    }


def evaluate(n, exhaustive):
    histories = (
        product((0, 1), repeat=n)
        if exhaustive
        else [tuple(int(BLOCK[j % len(BLOCK)]) for j in range(n))]
    )
    trials = [round_trip(bits, i) for bits in histories for i in range(n)]
    result = {
        "length": n,
        "histories": len(trials) // n,
        "source": "all" if exhaustive else "repeated_block",
        "round_trips": len(trials),
        "raw_bits_per_method": n,
    }
    for k, method in enumerate(METHODS):
        build, change, before, after = (
            [trial[col][k] for trial in trials] for col in range(4)
        )
        if len(set(build)) != 1 or any(
            c != change[j % n] for j, c in enumerate(change)
        ):
            raise ArithmeticError("content-dependent product count")
        result[method] = {
            "cache_integers": (2, 2 * n, 4 * (n - 1))[k],
            "build_mul": build[0],
            "one_change_mul": spread(change),
            "first_middle_last_mul": [change[i] for i in (0, n // 2, n - 1)],
            "edit_undo_reapply_mean_mul": Q(3 * sum(change), len(change)),
            "build_cache_bits": spread(before),
            "edited_cache_bits": spread(after),
        }
    return result


def study():
    return {
        "study": "ORBIT",
        "h": Q(1, 16),
        "fixed": {
            "factors": FACTORS,
            "integers": 8,
            "bits": payload(FACTORS),
            "build_mul": 4,
        },
        "block": BLOCK,
        "rows": [evaluate(8, True)] + [evaluate(n, False) for n in (8, 32, 128, 512)],
        "order": "Oldest first. Match=1. The initial uniform row is stationary before the first report.",
        "verification": "Exact U,D masses agree after build, flip, undo and reapply. Undo and reapply restore every cached integer and raw bit.",
        "cost": "A row product costs 4 integer multiplications, an internal product 8, even with unit entries. Uniform contraction uses sums. Factors cost 4 once. No division or normalization is needed for equality.",
        "changes": "One change is a flip, undo or reapplication at the same index, each with equal cost and no saved versions. Examples use indices 0, n/2, n-1. Means weight histories and indices uniformly.",
        "storage": "Each method needs n raw bits and the fixed table, plus the stated cache. Replay retains its final pair, prefix every pair, tree only internal matrices. Undo restores build bits and reapply restores edited bits.",
        "units": "Cache bits sum positive integer bit lengths without reduction. Excludes transient operands, indexing, object overhead and verification copies. Neither peak RSS nor runtime is measured.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))

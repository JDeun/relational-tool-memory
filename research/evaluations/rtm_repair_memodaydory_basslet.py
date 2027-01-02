"""BASSLET. Population identification with two noisy readings per tool.

Write C_i=(-1)^f_i for the command's true sign. The normalized row for
response z is (4+3*(-1)^z C_i)/8. Independent errors on one wiring give
the product of these two rows. Therefore singles recover E[C_i] and a
paired probe recovers E[C_i C_j], by dividing observed signed moments by
3/4 and 9/16 respectively. Two distinct same-side characters multiply to
the remaining one. A repeat squares to one. The constant, the six singles
and the nine cross products form the orthogonal Walsh basis on four bits.
Each selected cross pair contributes precisely one new coefficient. The
mass of t=r is (1+E[C_0 C_3])/2. Omitting a character D leaves the two
laws (1+D)/16 and (1-D)/16 indistinguishable on every remaining row.

A single command repeated forever reveals its true bit, not other bits.
All observations restricted to one side of a tool, including adaptive
repetitions, depend only on that side's two bits. Taking both sides on
separate independent tools gives products of marginal probabilities,
not same-wiring correlations. This is a population result with known,
independent observation errors. No finite sample guarantee is implied.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import gcd

BITS = (0, 1)
STATES = tuple(product(BITS, repeat=4))
LEFT = (0, 1, 2)
RIGHT = (3, 4, 5)
CROSS = tuple(product(LEFT, RIGHT))
WITHIN = tuple(combinations(LEFT, 2)) + tuple(combinations(RIGHT, 2))
REPEAT = tuple((i, i) for i in range(6))
ONE = (1,) * 16
TARGET = tuple(int(r == t) for r, _, t, _ in STATES)


def truth(state):
    r, a, t, b = state
    return r, a, r ^ a, t, b, t ^ b


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def multiply(x, y):
    return tuple(a * b for a, b in zip(x, y, strict=True))


def observations():
    """Integer numerators with a shared denominator per measurement type."""
    singles = {
        i: tuple(tuple(7 if truth(h)[i] == z else 1 for h in STATES) for z in BITS)
        for i in range(6)
    }
    pairs = {
        (i, j): tuple(
            multiply(singles[i][x], singles[j][y]) for x, y in product(BITS, repeat=2)
        )
        for i, j in CROSS + WITHIN + REPEAT
    }
    return singles, pairs


def extend(basis, rows):
    """Fraction-free elimination over Q. Each nonzero scaling preserves span."""
    out = dict(basis)
    for row in rows:
        v = tuple(row)
        while any(v):
            pivot = next(i for i, x in enumerate(v) if x)
            if pivot not in out:
                scale = gcd(*v) * (1 if v[pivot] > 0 else -1)
                out[pivot] = tuple(x // scale for x in v)
                break
            ref = out[pivot]
            v = tuple(
                ref[pivot] * x - v[pivot] * y for x, y in zip(v, ref, strict=True)
            )
    return out


def observed(rows, den, law):
    result = tuple(dot(row, law) / den for row in rows)
    if sum(result) != 1:
        raise ArithmeticError("invalid distribution")
    return result


def characters(singles, pairs):
    """Invert measurement rows and verify the full inverse transformation."""
    basis = [ONE]
    for i, (minus, plus) in singles.items():
        c = tuple(Q(x - y, 6) for x, y in zip(minus, plus, strict=True))
        if c != tuple((-1) ** truth(h)[i] for h in STATES):
            raise ArithmeticError("single channel")
        basis.append(c)
    for pair, rows in pairs.items():
        i, j = pair
        c = tuple(Q(a - b - d + e, 36) for a, b, d, e in zip(*rows, strict=True))
        if c != multiply(basis[i + 1], basis[j + 1]):
            raise ArithmeticError("joint channel")
        if pair in CROSS:
            basis.append(c)
        elif c not in basis[:7]:
            raise ArithmeticError("unexpected same-side information")
    # Column orthogonality checks recovery of every point mass, hence all laws.
    columns = tuple(zip(*basis, strict=True))
    for i, x in enumerate(columns):
        for j, y in enumerate(columns):
            if dot(x, y) != 16 * (i == j):
                raise ArithmeticError("Walsh inversion")
    return basis


def witness(missing, character, singles, pairs):
    laws = [tuple(Q(1 + sign * v, 16) for v in character) for sign in (1, -1)]
    if any(sum(law) != 1 or min(law) < 0 for law in laws):
        raise ArithmeticError("witness positivity")
    for channel in singles.values():
        if observed(channel, 8, laws[0]) != observed(channel, 8, laws[1]):
            raise ArithmeticError("single-channel separation")
    differing = []
    for pair, rows in pairs.items():
        if observed(rows, 64, laws[0]) != observed(rows, 64, laws[1]):
            differing.append(pair)
    if differing != [missing]:
        raise ArithmeticError("witness separation")
    equal_mass = [dot(TARGET, law) for law in laws]
    if (equal_mass[0] != equal_mass[1]) != (missing == (0, 3)):
        raise ArithmeticError("source equality")
    return {
        "omitted": missing,
        "laws": laws,
        "same_source_mass": equal_mass,
        "omitted_reply_laws": [observed(pairs[missing], 64, law) for law in laws],
    }


def subsets(base, pairs):
    spaces = {0: base}
    rows = []
    for mask in range(1 << len(CROSS)):
        if mask:
            bit = mask & -mask
            pair = CROSS[bit.bit_length() - 1]
            spaces[mask] = extend(spaces[mask ^ bit], pairs[pair])
        basis = spaces[mask]
        rank = len(basis)
        same = len(extend(basis, [TARGET])) == rank
        if rank != 7 + mask.bit_count() or same != bool(
            mask & (1 << CROSS.index((0, 3)))
        ):
            raise ArithmeticError("rank or target membership")
        rows.append(
            {
                "mask": mask,
                "rank": rank,
                "same_source": same,
                "full": rank == len(STATES),
            }
        )
    return rows


def minimal(rows, key):
    size = min(row["mask"].bit_count() for row in rows if row[key])
    return {
        "size": size,
        "sets": [
            [pair for i, pair in enumerate(CROSS) if mask >> i & 1]
            for row in rows
            if row[key] and (mask := row["mask"]).bit_count() == size
        ],
    }


def study():
    singles, pairs = observations()

    def single_space(cmds):
        return extend({}, [ONE] + [row for i in cmds for row in singles[i]])

    base = single_space(range(6))
    ranks = {
        "one_command": len(single_space((0,))),
        "first_side": len(single_space(LEFT)),
        "second_side": len(single_space(RIGHT)),
        "all_singles": len(base),
        "with_repeats": len(extend(base, [r for k in REPEAT for r in pairs[k]])),
        "with_all_same_side": len(
            extend(base, [r for k in WITHIN + REPEAT for r in pairs[k]])
        ),
    }
    if tuple(ranks.values()) != (2, 4, 4, 7, 7, 7):
        raise ArithmeticError("single-side rank")
    basis = characters(singles, pairs)
    rows = subsets(base, pairs)
    return {
        "state_order_r_a_t_b": STATES,
        "cross_mask_order": CROSS,
        "coefficients": {
            "single_denominator": 8,
            "pair_denominator": 64,
            "single_reply_order": BITS,
            "pair_reply_order": tuple(product(BITS, repeat=2)),
            "singles": [singles[i] for i in range(6)],
            "pairs": [{"commands": k, "rows": v} for k, v in pairs.items()],
        },
        "ranks": ranks,
        "rank_counts": dict(Counter(row["rank"] for row in rows)),
        "subsets": rows,
        "minimum_same_source": minimal(rows, "same_source"),
        "minimum_full": minimal(rows, "full"),
        "witnesses": [
            witness(k, basis[i + 7], singles, pairs) for i, k in enumerate(CROSS)
        ],
        "proof": __doc__,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )

"""Observable linear functions of arbitrary sign and causal-type distributions."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

M = "XYU"
S = (-1, 1)
P = Q(3, 4)
F = Q(3, 5)


def states(n):
    return [(k, z) for k in M for z in product(S, repeat=n)]


def rank(rows):
    basis = {}
    for v in rows:
        row = list(map(Q, v))
        for j in sorted(basis):
            if row[j]:
                row = [x - row[j] * y for x, y in zip(row, basis[j], strict=True)]
        i = next((k for k, x in enumerate(row) if x), None)
        if i is not None:
            basis[i] = [x / row[i] for x in row]
    return len(basis)


def coefficient(action, mechanism):
    if "X" in action and "Y" in action:
        return Q(0)
    if "X" in action and mechanism != "X":
        return Q(0)
    if "Y" in action and mechanism != "Y":
        return Q(0)
    return P ** action.count("P") * F ** (action.count("X") + action.count("Y"))


def solve(n):
    bank = states(n)
    rows = [[1] * len(bank)]
    for mask in range(1, 2**n):
        chosen = [i for i in range(n) if mask >> i & 1]
        signs = [prod(bits[j] for j in chosen) for _, bits in bank]
        # Each expectation is a signed sum of observable response probabilities.
        for op in "PXY":
            cmd = op + "P" * (len(chosen) - 1)
            rows.append(
                [s * coefficient(cmd, k) for s, (k, _) in zip(signs, bank, strict=True)]
            )
        # Every other nonempty moment has this same sign monomial and a
        # three-valued coefficient, spanned by the rows obtained above.
        for seq in product("PXY", repeat=len(chosen)):
            cmd = "".join(seq)
            z = [coefficient(cmd, k) for k in M]
            assert z[2] == 0 or z[0] == z[1] == z[2]
    one = rank(rows)
    assert one == 1 + 3 * (2**n - 1)
    lag = (1 - 2 * Q(12, 100)) * (1 - 2 * Q(7, 100))
    for op in "XY":
        rows.append([P * F * lag * (k == op) for k, _ in bank])
    both = rank(rows)
    assert both == len(bank)
    return [n, one, both, P * F * lag]


def study():
    return [solve(n) for n in range(1, 5)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))

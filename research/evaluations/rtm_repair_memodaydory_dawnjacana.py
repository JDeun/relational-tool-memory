"""Exact finite trajectory check with exogenous actions during ledger repairs."""

import json
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)
W = ((1, 2), (2, -1))
U = ((1, -1), (2, 1))
V = ((1, 1), (-1, 2))
I = range(2)


def apply(a, x):
    return tuple(sum(row[i] * x[i] for i in I) for row in a)


def block(x, r, kind):
    gates = (r, -r / 2)
    if kind == "matrix":
        m = [
            [W[i][j] + sum(U[i][k] * gates[k] * V[k][j] for k in I) for j in I]
            for i in I
        ]
        y = apply(m, x)
    elif kind == "adapter":
        z = apply(U, tuple(a * b for a, b in zip(gates, apply(V, x), strict=True)))
        y = tuple(a + b for a, b in zip(apply(W, x), z, strict=True))
    else:
        y = tuple(
            sum(x[j] * W[i][j] for j in I)
            + sum(x[j] * U[i][k] * gates[k] * V[k][j] for j in I for k in I)
            for i in I
        )
    return tuple(x[i] + max(0, y[i]) ** 2 / 8 for i in I)


def trace(x, observed, kind, log=None):
    sums = 0
    ids = []
    state = []
    for t, z in enumerate(observed):
        proposal = int(x[1] > x[0])
        action = proposal if log is None else log[t]
        sums += z * (1 - 2 * action)
        x = block(x, Q(sums, 4), kind)
        state.append((sums, x, proposal, tuple(int(a >= 0) for a in x)))
        ids.append(action)
    return tuple(ids), tuple(state)


def study():
    changed = total = 0
    for raw, a, b in product(product(SIG, repeat=2), SIG, SIG):
        x = tuple(map(Q, raw))
        performed = trace(x, (a, b), "matrix")[0]
        states = []
        for z in (a, -a, 0, -a, a):
            paths = [
                trace(x, (z, b), k, performed) for k in ("matrix", "adapter", "direct")
            ]
            assert paths[0] == paths[1] == paths[2] and paths[0][0] == performed
            states.append(paths[0][1])
            total += 1
        assert states[0] == states[4] and states[1] == states[3]
        changed += states[1][1][2] != performed[1]
    return {"paths": total, "changed": changed}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

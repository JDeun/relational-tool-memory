"""Random forcing, restored after each response. Integrate out the known fair command."""

import json
from itertools import combinations, product

import rtm_repair_memodaydory_swiftplover as a

Q, S = a.Q, a.SIG
R = Q(3, 5)
C = Q(4, 5)


def observational(mechanism, s):
    # Common parent drives X and noisy Y. Reverse direction takes Y as the source.
    p = {xy: Q(0) for xy in a.PAIRS}
    for u, noise in a.PAIRS:
        xy = (u, u * noise)
        p[xy[::-1] if mechanism == "Y" else xy] += (1 + noise * R * s) / 4
    return list(p.values())


def law(cmd, mech, d):
    out = {}
    for log in product(S, repeat=len(cmd)):
        state = [Q(1, 2)] * 2
        for k, w in zip(cmd, log, strict=True):
            post = [
                p * (1 + C * R * s * w * (k == mech)) / 2
                for s, p in zip(S, state, strict=True)
            ]
            state = [(1 - d) * u + d * v for u, v in zip(post, post[::-1], strict=True)]
        out[log] = sum(state)
    assert sum(out.values()) == 1
    return out


def solve(g, l, cmd):
    factor = (1 - 2 * g) * (1 - 2 * l)
    d = (1 - factor) / 2
    bank = {k: law(cmd, k, d) for k in "XYU"}
    same = [x + y for x, y in combinations(bank, 2) if bank[x] == bank[y]]
    acc = sum(max(b[key] for b in bank.values()) for key in bank["X"]) / 3
    for k, table in bank.items():
        for i, j in combinations(range(len(cmd)), 2):
            m = sum(obs[i] * obs[j] * val for obs, val in table.items())
            assert m == (C * R) ** 2 * factor ** (j - i) * (cmd[i] == cmd[j] == k)
    return [g, l, cmd, acc, same]


def study():
    assert all(observational(m, s) == a.joint(R, s) for s in S for m in "XYU")
    return [
        solve(g, l, cmd)
        for g, l in [(Q(0), Q(0)), (Q(1, 10), Q(1, 5)), (Q(1, 2), Q(0))]
        for cmd in ("X", "XX", "XY", "XXYY")
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))

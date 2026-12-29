"""A fixed budget with and without a per-target inspection limit."""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import numpy as np
import rtm_repair_memodaydory_plainsnowfinch as a

SEEDS = range(160301001, 160301005)
RHO = (0.0, 0.1, 0.25, 0.5)
STATES = np.array(list(product(range(2), repeat=3)))
# Target X, target Y, peer. Rows are agreement/disagreement, columns match/flip.
OBS = np.array([[[0.72, 0.02], [0.08, 0.18]], [[0.592, 0.148], [0.208, 0.052]]])
VALUE = np.einsum("tai,tbj->tabij", OBS[STATES[:, 0]], OBS[STATES[:, 1]]).reshape(
    8, 4, 4
)
PROBE = a.RATE[STATES]


def proof(rho):
    r = F(str(rho))
    S = (1 - r) ** 2 + r * r
    flip = (1 - (1 - 2 * r) / S) / 2
    assert 0 <= flip <= 1
    for x, y in product(range(2), repeat=2):
        if r == 0 and x != y:
            continue
        joint = [(1 - r if e == x else r) * (1 - r if e == y else r) for e in (0, 1)]
        assert joint[1] / sum(joint) == flip + (1 - 2 * flip) * F(x + y, 2)
    return float(flip)


def prior(rho):
    return 0.5 * np.prod(np.where(STATES[:, :2] == STATES[:, 2:], 1 - rho, rho), 1)


def terminal(p):
    return (p @ VALUE.reshape(8, 16)).reshape(4, 4).max(1).sum()


@lru_cache(None)
def solve(rho, cap, mode):
    @lru_cache(None)
    def rec(tally, wins):
        t = np.array(tally)
        u = np.array(wins)
        mass = prior(rho) * (PROBE**u * (1 - PROBE) ** (t - u)).prod(1)
        if t.sum() == 4:
            return terminal(mass), -1
        allowed = np.flatnonzero(t < [cap, cap, 4])
        if mode == "peer":
            allowed = [2]
        if mode == "target":
            allowed = [0, 1]
        if mode == "equal":
            allowed = [int(np.argmin(t[:2])) if min(t[:2]) < cap else 2]
        if mode == "weak":
            signs = (mass @ (2 * STATES - 1)) / mass.sum()
            allowed = [allowed[np.argmin(np.round(abs(signs[allowed]), 12))]]
        best = -1.0
        for j in allowed:
            step = np.eye(3, dtype=int)[j]
            v = sum(rec(tuple(t + step), tuple(u + b * step))[0] for b in (0, 1))
            if v > best + 1.0e-15:
                best = v
                idx = j
        return best, idx

    def tree(t, w, depth):
        if depth == 4:
            return []
        j = rec(tuple(t), tuple(w))[1]
        step = np.eye(3, dtype=int)[j]
        child = [tree(t + step, w + b * step, depth + 1) for b in (0, 1)]
        return [[j]] + [x + y for x, y in zip(*child)]

    z = np.zeros(3, int)
    return float(rec(tuple(z), tuple(z))[0]), [np.array(row) for row in tree(z, z, 0)]


def inspect(past, n, rho, cap, key, coins):
    code = np.zeros(n, int)
    counts = np.zeros((n, 3), int)
    m = np.tile(prior(rho), (n, 1))
    rows = np.arange(n)
    history = []
    for h in range(4):
        if key == "random":
            j = np.where(counts < [cap, cap, 4], coins[h], -1).argmax(1)
        else:
            j = solve(rho, cap, key)[1][h][code]
        level = counts[rows, j]
        assert np.all((level < cap) | (j == 2))
        pos = (level, 3 * rows + j)
        old = past.flag[pos]
        request = 1 - old
        try:
            past.flag[pos] = request
            answer = past.confirm(pos)
        finally:
            past.flag[pos] = old
        assert np.array_equal(past.flag[pos], old)
        good = answer == request
        history.append((j, old, request, answer))
        chance = PROBE.T[j]
        m *= np.where(good[:, None], chance, 1 - chance)
        counts[rows, j] += 1
        code = code * 2 + good
    return m / m.sum(1, keepdims=True), counts, history


def first(p):
    return (p >= p.max(1, keepdims=True) - 1.0e-13).argmax(1)


def read(m, flag, ans):
    obs = (flag != ans).reshape(-1, 2) @ np.array([2, 1])
    raw = (m @ VALUE.reshape(8, 16)).reshape(-1, 4, 4)[np.arange(len(m)), obs]
    j = first(raw)
    z = raw.reshape(-1, 2, 2)
    individual = np.column_stack([first(z.sum(2)), first(z.sum(1))]).ravel()
    return flag ^ np.column_stack([j // 2, j % 2]).ravel(), flag ^ individual


def trial(seed, k, n=2048):
    rng = np.random.default_rng(seed)
    rho = RHO[k % 4]
    cap = 1 if k >= 4 else 4
    peer = rng.integers(2, size=(n, 1))
    targets = peer ^ (rng.random((n, 2)) < rho)
    past = a.Past(rng, np.hstack([targets, peer]).ravel(), 4)
    coins = rng.random((4, n, 3))
    t, f, y = a.natural(rng, targets.ravel())
    pred = {}
    info = {}
    err = 0.0
    optimal = solve(rho, cap, "memory")[0]
    for mode in ("memory", "equal", "peer", "weak", "random"):
        m, counts, log = inspect(past, n, rho, cap, mode, coins)
        pred[mode], single = read(m, f, y)
        if mode == "memory":
            ref = counts
            pred["single"] = single
            p = np.ones((n, 2)) * 0.5
            delta = np.zeros_like(p)
            for j, old, req, response in log:
                delta += (j[:, None] == np.arange(2)) * np.where(
                    req == response, 1.0, -1.0
                )[:, None]
            p = a.posterior(delta).ravel()
            pred["unlinked"] = (a.tool_prob(f, y, p) > 0.5).astype(int)
        if mode != "random":
            val = solve(rho, cap, mode)[0]
            assert val <= optimal + 2e-12
            info[mode] = [int((ref != counts).any(1).sum()), n * (optimal - val)]
    assert past.calls == n * 4 * 5
    if cap == 4:
        err = abs(optimal - solve(rho, cap, "target")[0])
    assert err < 2.0e-12
    return a.report(
        t,
        t,
        pred,
        error=err,
        info=info,
        changed=int(ref[:, 2].sum()),
        conflict=int((y != f).sum()),
        value=optimal,
    )


def batch(seed):
    return [list(map(proof, RHO)), [trial(seed + k * 100, k) for k in a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

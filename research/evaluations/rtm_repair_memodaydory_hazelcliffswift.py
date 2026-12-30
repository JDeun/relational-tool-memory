"""Infer a distribution over old-to-current correspondences before dispatch."""

import json

import numpy as np
import rtm_repair_memodaydory_granitepondtern as study0
from rtm_repair_memodaydory_granitepondtern import core, gate

SEEDS = range(210301001, 210301005)
offsets = np.array([(j, k) for j in range(8) for k in range(6)])


def scenario(seed, k):
    return (seed - 1 + 2 * k) % 4


def mapping(s, t):
    group, feature = np.random.SeedSequence(s + 31000).spawn(34)[32:]
    r = scenario(s, t)
    a = (
        int(np.random.default_rng(group).integers(1, 8))
        if r == 2 or (r == 1 and t % 2 == 0)
        else 0
    )
    b = (
        int(np.random.default_rng(feature).integers(1, 6))
        if r == 2 or (r == 1 and t % 2 == 1)
        else 0
    )
    return a, b


def device(s, t, old=False, regime=None):
    if old:
        z = s + 30 if scenario(s, t) == 3 else s
        return study0.normal(z, t, True, regime)
    R, F, M, law, ask, audit = study0.normal(s, t, False, regime)
    a, b = mapping(s, t)
    display = np.roll(F, b, axis=-1)
    tags = np.roll(M, a, axis=-1)

    def query(x, r):
        return ask(np.roll(x, -b, axis=-1), r)

    def grade(z, prior, chosen, fresh):
        def back(j):
            return (j - a) % 8 if 0 <= j < 8 else j

        return audit(z, prior, back(chosen), back(fresh))

    return R, display, tags, law, query, grade


def permutation():
    T = gate.net.design(core.GRID)
    rows = []
    for shift in range(6):
        moved = gate.net.design(np.roll(core.GRID, -shift, axis=1))
        pos = (T.T @ moved).argmax(0)
        np.testing.assert_array_equal(T[:, pos], moved)
        rows.append(pos)
    return np.array(rows)


PERM = permutation()


def hypotheses(old):
    i, j = offsets.T
    groups = 1 + (old[0] - 1 + i) % 8
    pair = PERM[j][:, old[1]]
    ids = np.column_stack([pair, pair + 42 * groups[:, None]])
    class_id = (i != 0).astype(int) + 2 * (j != 0)
    prior = 0.2 / np.bincount(class_id)[class_id]
    return ids, prior


def marginal(X, y):
    L = X.transpose(0, 2, 1)
    G = L @ X + 3.0 * np.eye(4)
    rhs = L @ y
    b = np.linalg.solve(G, rhs[..., None])[..., 0]
    sign, ld = np.linalg.slogdet(G)
    assert np.all(sign == 1.0)
    return b, (rhs * b).sum(1) / 1.68 - 0.5 * (ld - 4 * np.log(3.0))


def evidence(R, F, M, obs, old, dense=False):
    h = gate.Features(R, M, obs, dense)
    ids, p = hypotheses(old)
    if dense:
        X = h.mat[:, ids].transpose(1, 0, 2)
    else:
        X = (
            np.stack([h.col(int(i)) for i in ids.ravel()])
            .reshape(len(ids), 4, -1)
            .transpose(0, 2, 1)
        )
    slopes, bf = marginal(X, obs[2])
    single = h.rhs / h.diag
    score = h.rhs * single / 1.68 + 0.5 * np.log(3.0 / h.diag)
    raw = np.r_[np.log(p) + bf, np.log(0.1), np.log(0.1 / len(score)) + score]
    weights = core.normalize(raw)
    coeff = weights[49:] * single
    np.add.at(coeff, ids, (weights[:48, None] * slopes))
    selected = np.lexsort((np.arange(len(coeff)), -np.round(abs(coeff), 10)))[:4]
    selected = selected[abs(coeff[selected]) > 1.0e-10]
    chosen = selected, coeff[selected]
    mode = int(np.flatnonzero(raw >= raw.max() - 1.0e-10)[0])
    if mode < 48:
        best = ids[mode], slopes[mode]
    elif mode == 48:
        best = np.empty(0, int), np.array([])
    else:
        best = np.array([mode - 49]), np.array([single[mode - 49]])
    full = gate.apply(F, M, (np.arange(len(coeff)), coeff))
    return gate.apply(F, M, chosen), chosen, weights, full, gate.apply(F, M, best)


def trial(seed, k, trained, rate, n=256):
    saved = {}

    def learn(R, F, M, obs, old, dense=False):
        z, chosen, w, full, mode = evidence(R, F, M, obs, old, dense)
        if not dense:
            saved.update(w=w, full=full, mode=mode)
        else:
            for actual, key in [(w, "w"), (full, "full"), (mode, "mode")]:
                np.testing.assert_allclose(actual, saved[key], atol=2.0e-12, rtol=0.0)
        return z, chosen

    def extend(state, alt, info):
        alt.update(
            entire=saved["full"],
            strongest=saved["mode"],
            fixedmass=gate.decode(
                state["R1"], state["F1"], state["M1"], state["obs"], state["old"]
            )[0],
        )

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(["entire", "strongest", "fixedmass"])

    row = study0.compare(
        seed,
        k,
        trained,
        rate,
        n,
        device=device,
        controls=("fixedhist",),
        learn=learn,
        extend=extend,
        after=after,
    )
    r = scenario(seed, k)
    a, b = mapping(seed, k)
    w = saved["w"]
    ids = (offsets[:, 0] != 0).astype(int) + 2 * (offsets[:, 1] != 0)
    masses = np.r_[np.bincount(ids, weights=w[:48], minlength=4), w[48:].sum()]
    q = np.r_[w[:48], w[48:].sum()]
    j = 6 * a + b if r != 3 else 48
    row["info"]["movement"] = (
        [int(r == i) for i in range(4)]
        + [round(1.0e6 * x) for x in masses]
        + [round(1.0e6 * q[j]), int(j == q.argmax()), int(w[48:].sum() >= 0.5)]
    )
    return row


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

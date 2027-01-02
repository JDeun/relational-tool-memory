"""Factor the value of a regime check from its stopping rule."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_maplefordjay as c
import rtm_repair_memodaydory_mistymeadowtern as port
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h

SEEDS = range(196701001, 196701005)


def device(seed, k, history=False, flip=0.08):
    R, law = m.observed(seed + (6000 if history else 12000), k, 32, 0.19)
    rng = np.random.default_rng(seed + (10000 if history else 19000))
    flag = rng.choice([False, True], size=R.shape[:2])
    switch = flag ^ (rng.random(flag.shape) < 0.08)
    ix = (-law).argsort(axis=2)[..., :2]
    swapped = law.copy()
    np.put_along_axis(
        swapped, ix, np.take_along_axis(law, ix[..., ::-1], axis=2), axis=2
    )
    now = np.where(switch[..., None], swapped, law)
    if not history:
        return R, flag, now, law + swapped - now
    train = c.stream(seed, 0)
    freq = (
        np.stack(
            [train.multinomial(256, p) for p in now.reshape(-1, R.shape[-1])]
        ).reshape(R.shape)
        / 256.0
    )
    return R, flag, freq


def scenario(seed, k, rho, assume):
    params = c.regression(*device(seed, k, True))
    R, F, x, y = device(seed, k)
    if port.reverse(seed):
        x, y = y, x
    P, Q = [c.shift.predict(R, z, params) for z in (F, ~F)]
    A = assume * P + (1.0 - assume) * Q
    B = (1.0 - assume) * P + assume * Q
    law = rho * x + (1.0 - rho) * y
    return (
        (A + B) * 0.5,
        law,
        {"plain": R, "pooled": m.layer(R, params[2]), "trust": A, "reverseflag": B},
    ), (A, B)


def fixed(bank, U, budget):
    L, fee, get, _order = bank
    p = 0.5
    used = []
    for _ in range(budget):
        gain, _, post = port.values(p, L, U)
        gain -= fee
        gain[used] = -np.inf
        j = int(gain.argmax())
        p = post[j, get(j)]
        used.append(j)
    return float(p), len(used), int(np.rint(fee[used].sum() * 10000))


def paired(target, groups, pred, left, right):
    x, y = pred[left] == target, pred[right] == target

    def tally(x, y):
        return [int((x & ~y).sum()), int((~x & y).sum())]

    return (
        tally(x[::2] & x[1::2], y[::2] & y[1::2])
        + tally(x[groups == 0], y[groups == 0])
        + tally(x[groups == 1], y[groups == 1])
    )


def run(seed, k, trained, n, rho, assume):
    tables = []

    def build(z, i):
        bundle, ab = scenario(z, i, rho, assume)
        tables.extend(ab)
        return bundle

    def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        wt = m.weights(w, coef, act, y)

        def probs(R):
            z = a.c.mix(h.project(v, trained[1][2], R), wt)
            return z / z.sum(1, keepdims=True)

        P, Q = map(probs, tables)
        bank = port.panel(seed)
        data = []
        for j, (budget, cost) in enumerate(((1, 0.0), (1, 0.05), (4, 0.0), (4, 0.05))):
            choices, U = port.utility(P, Q, g.public(v), v.u, cost)
            v0 = U[:, :, req[::2]]
            for rule in ("value", "information", "noprobe", "forced"):
                p, count, fee = (
                    fixed(bank, v0, budget)
                    if rule == "forced"
                    else port.select(bank, v0, rule, 0 if rule == "noprobe" else budget)
                )
                take = (p * U[0] + (1 - p) * U[1]).argmax(0)
                pred[rule + str(j)] = choices[np.repeat(take, 2), np.arange(len(v.u))]
                data.extend((count, fee))
        return {"attempt": data}

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        for j in "0123":
            for left, right in (
                ("value", "information"),
                ("forced", "information"),
                ("value", "noprobe"),
            ):
                row["info"][left + right + j] = paired(
                    target, groups, pred, left + j, right + j
                )
        return row

    with (
        patch.object(m.initial_policy.base, "table", c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=inspect)


def trial(seed, k, trained, n=256):
    return run(seed, k, trained, n, 1.0, 1.0)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""R6030. Value pre-observation decisions using the same outcomes for both alternatives."""

import numpy as np
import rtm_blind_allocate as plan

s = plan.s
d = s.d
DEST = d.file(6030, "allocate-score")
COST = np.array([0.0, 1.0, 2.0, 0.65])
DIRECT = (4, 6, 7, 9)
INTERNAL = (1, 2)


def branches(v, r, w, ok, j):
    # Index without the observed B. The same choice applies to both branches.
    m = ok if j < 2 else 1 - ok
    rows = np.argsort(s.plan.feed.obs.perm())[w * 12 : w * 12 + 12]
    ids = 4 * rows + 2 * m + 1 - j % 2
    gate = np.take(v["gate"], ids, axis=3)
    status = np.take(r["status"], ids, axis=4)
    one = (status[..., None] == np.arange(4)).astype(float)
    # model, strategy, regime change, history bin, replicate, tool, outcome
    base = np.einsum(
        "mabhrftk,cbht->machrfk", one, r["mass"][:, w, :, :, j], optimize=True
    )
    centered = base[:, 5:6] * 0.875 + np.array([0.125, 0.0, 0.0, 0.0])
    share = base[:, [0, 2, 3, 0]]
    selected = np.where(gate[:, [0, 1, 2, 1], None, ..., None], share, centered)
    focus = np.stack(
        [
            np.zeros(4),
            np.zeros(4),
            np.full(4, 1 / 8),
            np.full(4, 32 / 384),
            np.full(4, 80 / 384),
            v["priority"],
        ]
    )
    u = focus[None, :, None, None, None, :, None]
    control = base[:, [2, 0, 5, 6, 7, 7]] * (1 - u) + u * np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate((selected, control), axis=1), gate


def summarize(v, r):
    # Conditional axes: model, policy, stable/swap, regime, repeat, nominal correctness.
    results = np.zeros((2, 10, 2, 4, 12, 2, 4))
    uses = np.zeros((2, 3, 4, 12, 2))
    for w, ok, j in np.ndindex(4, 2, 4):
        probs, g = branches(v, r, w, ok, j)
        results[:, :, :, w, :, ok] += probs.mean((3, 5)) / 4
        uses[:, :, w, :, ok] += g.mean((2, 4)) / 4
    np.testing.assert_allclose(results.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        results[:, 4:9], r["conditional"][:, [2, 0, 5, 6, 7]], atol=1e-12, rtol=0
    )
    correct = r["correct"]
    frac = correct.mean(-1)[:, None, None, None]
    used = (uses[..., 1] * frac + uses[..., 0] * (1 - frac)).mean(-1)
    modes = results.mean((3, 4))
    rates = modes[..., 1, :] * frac + modes[..., 0, :] * (1 - frac)
    costs = modes @ COST + 0.0725
    pair = np.where(correct[:, None, None, :], costs[..., 1, None], costs[..., 0, None])
    cost = pair.mean(-1)
    np.testing.assert_allclose(rates @ COST + 0.0725, cost, atol=1e-12, rtol=0)
    world = results.mean(4) @ COST + 0.0725
    wc = world[..., 1] * frac + world[..., 0] * (1 - frac)
    diff, se, keep = s.compare(pair, rates, 1, DIRECT)
    inside = [s.compare(pair, rates, i, INTERNAL) for i in (0, 3)]
    unique = np.logical_and(inside[0][2], inside[1][2])
    pred = (used[:, 1, 3] < 1) & (diff[:, 4, 0] >= 0.005)
    return {
        "conditional": results,
        "use": used,
        "rates": rates,
        "cost": cost,
        "world": wc,
        "pair": pair,
        "delta": diff,
        "se": se,
        "keep": keep,
        "unique": unique,
        "prediction": pred,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[6029])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(z, v[k])
    r = d.io.load(s.DEST, d.PINS[6027])
    result = summarize(v, r)
    return {
        "run": 6030,
        "registration": plan.REG,
        "sources": [d.PINS[n] for n in (6027, 6029)],
        "arms": plan.ARMS,
        "candidate": bool(result["keep"].all()),
        "unique": bool(result["unique"].all()),
        "layout": "Conditional as R6027. Use: model, internal/conditional/odds gate, pre-shift world. World costs: model,policy,stable/swap,world.",
    }, result


if __name__ == "__main__":
    d.io.save(DEST, *report())

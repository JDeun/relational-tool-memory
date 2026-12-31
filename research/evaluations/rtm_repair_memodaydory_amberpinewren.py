"""Measure representation and interpretation loss on the same public history."""

import json

import numpy as np
import rtm_repair_memodaydory_tealridgeauk as x
from rtm_repair_memodaydory_tealridgeauk import a, b, f, lut, q

SEEDS = range(282301001, 282301009)


def pair_likelihood(flag, first, second, same, masked):
    # Independent enumeration of the two observed change bits.
    rate = 0.5 if flag else 0.2
    prob = np.array([1 - rate, rate])
    noise = np.array([[4, 1], [1, 0]]) / 6
    both = np.outer(prob, prob)
    tied = np.diag(prob)
    dist = 0.95 * np.where(same[:, None, None], tied, both) + 0.05 * noise
    z = dist[:, first]
    return z[:, [second, second ^ int(masked)]] / z.sum(1)[:, None]


def verify(row, flag):
    board, api, act, ev, *_ = row
    req = board.options[act]
    same = q.d.e.u.LINK[:, api.scout.cell, req.cell].astype(bool)
    masked = act < 2 or flag // 2 % 2 == 0
    check = pair_likelihood(flag % 2, *row[7], same, masked)
    assert np.max(abs(ev - check)) < 1e-11


def start(params, k):
    _, state, coef, _ = q.v.r.start(params, k)
    cold = (np.full(10, 0.1), *state[1:])
    return (cold, cold), coef


def regret(joint, w, ans):
    h = joint.sum(1)
    z = joint.sum(0)
    return [
        float(w),
        float((w - h[1]) ** 2),
        float(h.max() - h[int(w > 0.5 + 1e-12)]),
        float(z.max() - z[q.rank(ans)]),
        float(np.square(z - ans).sum()),
    ]


def estimate(records, k, params, rule, tag):
    states, coef = start(params, k)
    prior = 0.5
    signs = []
    losses = []
    for row, pack, mask, preds, joint, _ in records:
        if tag == "pool":
            verify(row, k)
        post, _, w, _ = q.estimate(states, prior, row[3], mask)
        ans = post.ravel() @ pack[2]
        preds[tag] = ans
        losses.append(regret(joint, w, ans))
        signs.append(row[6])
        states = tuple(
            q.v.r.advance(state, ev, signs, coef, rule)
            for state, ev in zip(states, (row[3], q.swap(row[3], mask)), strict=True)
        )
        prior = 0.5 if tag == "balanced" else w
    return losses


def run(seed, k, kind, interrupt, weights, model, bank, params):
    records, ref = x.live(
        x.release(seed, k, kind, interrupt, x.truth(seed, k)),
        k % 2,
        weights,
        model,
        bank,
    )
    bad = x.check(records, ref, q.v.c.pivot(seed, k) - 1)
    loss = {
        tag: estimate(records, k, params, rule, tag)
        for tag, rule in [("pool", "pool"), ("dense", "dense"), ("balanced", "dense")]
    }
    result = x.report(seed, k, kind, interrupt, records, bad)
    result["loss"] = loss
    return result


def batch(seed, idx, weights, model, bank):
    params = q.j.h.fit(seed)
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            params,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

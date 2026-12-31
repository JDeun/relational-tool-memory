"""Test current hidden influence by solving the exact finite-coordinate problem."""

import json
from copy import copy
from itertools import product

import numpy as np
import rtm_repair_memodaydory_cloudwoodpiper as b
import rtm_repair_memodaydory_cobaltpondlark as a
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(332301001, 332301009)
SIGN = np.array([1.0, 0.0, -1.0])
SLACK = 1.01e-10


def minimum(weight, d):
    i = np.arange(len(d))
    order = np.argsort(d, kind="stable")
    rank = np.argsort(order)
    high = weight.argmax(0)
    low = weight.argmin(0)
    choices = np.where(rank[None, :] < np.arange(len(d) + 1)[:, None], high, low)
    w = weight[choices, i]
    margin = (w @ d) / w.sum(1)
    k = int(margin.argmin())
    return float(margin[k]), choices[k]


def brute(weights, d):
    indices = np.array(list(product(range(3), repeat=len(d))))
    w = weights[indices, np.arange(len(d))]
    return float(np.min((w @ d) / w.sum(1)))


def certify(g, obs, y):
    row, mask, pack = obs
    joint = g.p * like(row, mask)[None]
    F = a.encode(joint / joint.sum(), g.p.sum((1, 2, 3)), joint.sum(), pack[2], mask)
    _, _, p, C = F

    def vary(sign):
        other = copy(g)
        other.h = g.h * np.broadcast_to(sign, (9,))[:, None]
        return other.read(F)

    samples = [vary(s) for s in SIGN]
    assert abs(samples[0][0] - y).max() < 1e-10
    S = np.stack([v[2] for v in samples])
    weight = p[None, :] * np.exp(S - S.max())
    k = a.q.rank(y)
    worst = float("inf")
    for j in range(4):
        if j == k:
            continue
        margin, where = minimum(weight, C[:, k] - C[:, j])
        if margin < worst:
            worst = margin
            axis = where
            rival = j
    answer, _, logits = vary(SIGN[axis])
    assert abs(S[axis, np.arange(9)] - logits).max() < 1e-10
    err = abs(answer[k] - answer[rival] - worst)
    assert err < 1e-10
    flips = [a.q.rank(v[0]) != k for v in samples[1:]]
    changed = a.q.rank(answer) != k
    if worst > SLACK:
        assert not changed and not any(flips)
    if worst < -SLACK:
        assert changed
    dist = max(float(abs(v[0] - y).max()) for v in samples[1:])
    return [
        float(worst),
        int(changed),
        *map(int, flips),
        dist,
        float(err),
        float(abs(g.h).max()),
    ]


def audit(ar, p, models, base, seq, t, control):
    state = a.readers(ar, p, models, False)["memory"]
    details = []
    for e in seq:
        details.append(certify(state, e[:3], e[3]["memory"]))
        pred = state.see(*e[:3])
        assert a.snapshot(state, pred, state.h) == e[4]
    return {"cert": details}


def run(*args, **kw):
    return b.run(*args, observer=audit, **kw)


def study(seeds):
    return a.model.study(
        seeds,
        train=a.r.train,
        run=run,
        paths_fn=lambda: b.PATHS,
        cls=a.r.State,
        execute=a.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

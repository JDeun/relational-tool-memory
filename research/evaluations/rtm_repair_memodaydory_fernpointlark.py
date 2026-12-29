"""Minimize each signed margin on the five feasible residual vertices."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudhillauk as m
from rtm_repair_memodaydory_chalkdawnrobin import head, safe, vote
from rtm_repair_memodaydory_cloudhillauk import a, d, g, h, net, t

SEEDS = range(193301001, 193301005)


def vertex(x, miss, rows, gain, bias):
    n, width = x.shape
    idx = np.arange(n)
    top = head(x, gain, bias).argmax(1)
    low = np.sqrt(
        (
            np.maximum(
                0.0,
                np.linalg.norm(x, axis=1) - miss * np.linalg.norm(rows, axis=2).max(1),
            )
            ** 2
        )
        / width
        + 1.0e-6
    )
    xs = x[:, None, :] + miss[:, None, None] * rows
    high = np.sqrt(np.mean(xs * xs, axis=2).max(1) + 1.0e-6)
    score = xs * gain
    gap = (score[idx, :, top][:, :, None] - score).min(1)
    floor = np.minimum(gap / low[:, None], gap / high[:, None]) + bias[top, None] - bias
    floor[idx, top] = np.inf
    good = -np.expm1(-np.maximum(0, floor.min(1) - 1.0e-10)) > 2.0e-12 * width**2
    return np.repeat(good.reshape(-1, 2).all(1), 2)


def forward(tool, v, S, wt, gain, bias, tight):
    n = len(v.u)
    row = np.arange(n)
    inp, nets, den = tool
    total = den * wt
    prob = total / total.sum(0)
    lead = prob.argmax(0)
    x = np.zeros((n, S.shape[2]))
    x[row, g.public(v)] = 1 - v.u

    def add(j, mask):
        ix = row[mask]
        if not len(ix):
            return
        gate, up, down = nets[j]
        z = np.maximum(net.activate(inp[ix], gate, up) @ down, 0.0)
        z[z.sum(1) == 0] = 1.0
        col = sum(z[:, b, None] * S[j, v.labels[ix, b]] for b in range(5))
        x[ix] += (v.u[ix] * prob[j, ix] / z.sum(1))[:, None] * col

    for j in (0, 1):
        add(j, lead == j)
    x -= x.mean(1, keepdims=True)
    rho = v.u * prob[1 - lead, row]
    omitted = S[1 - lead[:, None], v.labels]
    centered = omitted - omitted.mean(2, keepdims=True)
    certified = vertex(x, rho, centered, gain, bias)
    if tight:
        norm = np.linalg.norm(S - S.mean(2, keepdims=True), axis=2)
        rho *= norm[1 - lead[:, None], v.labels].max(1)
    broad = safe(x, rho, gain, bias)
    assert not (broad & ~certified).any()
    done = certified
    approx = vote(head(x, gain, bias))
    for j in (0, 1):
        add(j, (lead != j) & ~done)
    x -= x.mean(1, keepdims=True)
    answer = vote(head(x, gain, bias))
    return answer, done, approx, lead, broad


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req, tight=True):
    op = trained[1][2]
    tool = net.setup(v, net.fit(seed, op, factor=True))
    full = h.project(v, op, S, True)
    rng = np.random.default_rng(seed + 24000)
    width = S.shape[-1]
    gain = rng.choice([-1.0, 1.0], size=width, p=[0.12, 0.88]) * rng.uniform(
        0.65, 1.35, width
    )
    bias = rng.uniform(-0.35, 0.35, width)
    results = []
    for flip in (False, True, False, True):
        rec = t.edit(w) if flip else w
        wt = m.weights(rec, coef, act, y)
        ans, done, approx, lead, broad = forward(tool, v, S, wt, gain, bias, tight)
        ref = a.c.mix(full, wt)
        ref /= ref.sum(1, keepdims=True)
        exact = vote(head(ref - ref.mean(1, keepdims=True), gain, bias))
        np.testing.assert_array_equal(ans, exact)
        results.append((ans, done, approx, lead, exact, broad))
    for left, right in zip(results[:2], results[2:]):
        for q, r in zip(left, right):
            np.testing.assert_array_equal(q, r)
    ans, done, approx, lead, truth, broad = results[0]
    pred.update(signed=ans, signed_full=truth, unchecked=approx)
    return {
        "broad": [int((broad & req).sum()), int((results[1][5] & req).sum())],
        "signed": [
            int((done & req).sum()),
            int((results[1][1] & req).sum()),
            int(((lead != results[1][3]) & req).sum()),
            int(((approx != ans) & req).sum()),
            int(((ans != results[1][0]) & req).sum()),
        ],
    }


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""Decision value with hidden shared faults and request-specific deadlines."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_palecrow as d

c = d.c
SEEDS = range(81901001, 81901007)
VALID = d.ACT[:, None] // 2 != d.ACT[None, :] // 2
I, J = np.where(VALID)


class Plan(NamedTuple):
    first: np.ndarray
    branches: np.ndarray


def kernel(net, mode="all"):
    a = np.stack([d.likelihood(net, d.ACT, np.full(8, y), 1.0, mode).T for y in c.Y], 2)
    plus = a[:, :, 2]
    minus = a[:, :, 0]
    gate = np.stack((np.ones_like(plus), plus + minus, plus - minus), 2)
    tensor = a[:, :, :, None, None] * gate[:, None, None, :, :]
    targets = np.column_stack((net.target, d.CAUSE))
    return (tensor[..., None] * targets[:, None, None, None, None, :]).reshape(
        len(a), -1
    )


def moments(s, k):
    return (s @ k).reshape(len(s), 8, 3, 8, 3, 15)


def grid(t, q, goal="pair", timing=None):
    due = c.DUE[q[:, 0]] if timing is None else np.broadcast_to(timing, (len(q),))
    delay = due[:, None, None, None, None]
    a, b, u = (t[:, :, :, :, v, :] for v in range(3))
    if goal == "cause":
        score = (a[..., 12:] - b[..., 12:] * delay).max(-1) + delay[..., 0] * (
            (b[..., 12:] + u[..., 12:]).max(-1) + (b[..., 12:] - u[..., 12:]).max(-1)
        ) / 2
    else:
        ta, td, tu = [x[..., :12] for x in (a, b, u)]
        gain = abs(ta - delay * td) + delay * np.maximum(abs(td), abs(tu))
        if goal == "uniform":
            score = gain.mean(-1)
        else:
            assert goal == "pair"
            score = (gain * np.eye(3)[q].reshape(-1, 1, 1, 1, 12)).sum(-1) / 4
    return np.where(VALID[None, :, None, :], score, -10.0)


def arg(v):
    return v.round(12).argmax(-1)


def values(g):
    return g.max(3).sum(2)


def second(g, first):
    return Plan(first, arg(g[np.arange(len(first)), first]))


def first(a, b, p):
    return arg((1 - p) * values(a) + p * values(b))


def select(a, b, changed):
    return np.where(changed[:, None, None, None], b, a)


def score(g, plan):
    ids, branches = plan
    return np.take_along_axis(g[np.arange(len(ids)), ids], branches[:, :, None], 2).sum(
        (1, 2)
    )


def execute(dev, plan, q):
    i, branch = plan
    y = c.observe(dev, i)
    j = branch[np.arange(len(y)), 1 + y]
    assert (i // 2 != j // 2).all()
    due = c.DUE[q[:, 0]]
    return i, y, j, c.observe(dev, j, due), due


def brute(net, s, q, mode):
    # One device, all possible actual pairs.
    r = c.DUE[q[0, 0]]
    hit = []
    cause = []
    for y in c.Y:
        a = d.likelihood(net, I, 0 * I + y, 1.0, mode)
        output = []
        label = []
        for z in c.Y:
            joint = s * a * d.likelihood(net, J, 0 * J + z, r, mode)
            output.append(
                abs(c.take(joint @ net.target, np.tile(q, (len(I), 1)))).mean(1)
            )
            label.append((joint @ d.CAUSE).max(1))
        hit.append(sum(output))
        cause.append(sum(label))
    return np.stack(hit, 1), np.stack(cause, 1)


def verify(net, s, t, q, mode):
    old = []
    err = 0.0
    lo = 1.0
    for task in (q, (q + 1) % 3):
        grids = []
        for goal, truth in zip(
            ("pair", "cause"), brute(net, s, task, mode), strict=True
        ):
            g = grid(t, task, goal)
            x = g[0][I, :, J]
            err = max(err, float(abs(x - truth).max()))
            ids = arg(values(g))
            policy = second(g, ids)
            val = score(g, policy)[0]
            lo = min(lo, float(val - truth.sum(1).max()))
            grids.append(g)
        old.append(grids)
    for a, b in zip(*old, strict=True):
        reference = arg(b)
        for p in (0.2, 0.6, 0.9):
            ids = first(a, b, p)
            current = (1 - p) * score(a, second(a, ids)) + p * score(b, second(b, ids))
            blind = (1 - p) * a + p * b
            bound = values(blind).max(1)
            lo = min(lo, float((current - bound)[0]))
            chosen = arg(p * b)
            np.testing.assert_allclose(
                np.take_along_axis(b, chosen[..., None], 3),
                np.take_along_axis(b, reference[..., None], 3),
                atol=1.0e-11,
                rtol=0,
            )
    assert err < 1.0e-11 and lo >= -1.0e-11
    return [err, lo]


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    out = []
    for mode in ("all", "independent"):
        k = kernel(net, mode)
        for i in range(8):
            dev = c.draw(rng, 1, i)
            s = d.posterior(net, dev.history)
            out.append(verify(net, s, moments(s, k), dev.task, mode))
    return out


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

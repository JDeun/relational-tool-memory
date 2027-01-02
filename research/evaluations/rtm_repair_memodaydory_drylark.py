"""Two-step plans use no knowledge of the actual transcription or sensor outcome."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarplover as d

SEEDS = range(59401001, 59401017)
YES = 0.1 + 0.8 * (np.arange(1, 9)[:, None] == np.arange(9))
OUT = (1 - YES, YES)


def cost(p):
    m = p.sum(-1)
    full = m.sum(-1)
    return np.stack(
        (9 * (full - m[..., 1:].max(-1)), full - m[..., 0], 0.25 * full), -1
    )


def optimal(p, mode):
    values = []
    for first in OUT:
        z = p[:, None] * first[None, :, :, None]
        v = 0.0
        for second in OUT:
            post = z[:, :, None] * second[None, None, :, :, None]
            v = v + (-post.sum(-2).max(-1) if mode == "pair" else cost(post).min(-1))
        if mode == "different":
            v += np.eye(8)[None] * 100
        values.append(v)
    total = sum(v.min(-1) for v in values)
    a = total.round(13).argmin(1)
    row = np.arange(len(a))
    b = np.stack([v[row, a].round(13).argmin(1) for v in values], 1)
    return a, b, total[row, a]


def plan(p, mode):
    if mode in ("risk", "different", "pair"):
        return optimal(p, mode)[:2]
    if mode == "order":
        return np.zeros(len(p), int), np.ones((len(p), 2), int)
    a = p[:, 1:].sum(-1).round(13).argmax(1)
    b = np.stack(
        [(p * lik[a, :, None])[:, 1:].sum(-1).round(13).argmax(1) for lik in OUT], 1
    )
    return a, b


def terminal(z, loc, label):
    dist = d.norm(z)
    act = cost(dist).round(12).argmin(1)
    pos = dist[:, 1:].sum(-1).round(12).argmax(1) + 1
    false = (act == 0) & (pos != loc)
    correct = (act == 0) & (pos == loc)
    miss = (act == 1) & (loc != 0)
    hold = act == 2
    one, two = d.decide(dist.sum(1))
    return np.column_stack(
        (
            (one == d.BITS[label]).mean(1),
            two == label,
            false,
            correct,
            hold,
            miss,
            9 * false + miss + 0.25 * hold,
        )
    )


def expected(p, loc, label, choices, mode):
    a, b = choices
    scores = np.zeros((len(p), 8))
    mass = np.zeros(len(p))
    for i, first in enumerate(OUT):
        pre = p * first[a, :, None]
        k = b[:, i]
        copy = (a == k) & (mode != "fresh")
        for j, second in enumerate(OUT):
            lik = second[k]
            wt = first[a, loc] * np.where(copy, float(i == j), second[k, loc])
            z = (
                pre
                * np.where((copy & (mode == "aware"))[:, None], 1.0, lik)[:, :, None]
            )
            scores += wt[:, None] * np.column_stack((terminal(z, loc, label), a == k))
            mass += wt
    assert np.allclose(mass, 1.0)
    return scores.mean(0).round(10).tolist()


def evaluate(rows):
    data, loc, label = map(np.stack, zip(*rows, strict=True))
    p = d.norm(data)
    plans = {
        name: plan(p, name) for name in ("risk", "different", "pair", "find", "order")
    }
    arms = {name: expected(p, loc, label, v, "fresh") for name, v in plans.items()}
    for mode in ("naive", "aware"):
        arms[mode] = expected(p, loc, label, plans["risk"], mode)
    arms["none"] = terminal(p, loc, label).mean(0).round(10).tolist()
    return arms


def study(seeds=SEEDS):
    def trial(rng):
        return [evaluate([d.sample(rng, e) for _ in range(16)]) for e in d.TEST]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

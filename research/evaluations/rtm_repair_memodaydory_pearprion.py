"""Choose the law distribution at restart by predictive evidence, keeping budgets paired."""

import json

import numpy as np
import rtm_repair_memodaydory_redthrush as e
import torch

gen, b, learn, z = e.gen, e.b, e.learn, e.z
SEEDS = range(107701001, 107701005)
ARMS = (
    "memory",
    "external",
    "no_feedback",
    "raw",
    "adapter",
    "remove",
    "uniform",
    "equal",
    "heavy",
    "single",
    "mostly_pairs",
)


def group(single, null):
    return np.r_[np.full(22, single / 22), null, np.full(12, (1 - single - null) / 12)]


CAND = [
    np.full(35, 1 / 35),
    group(1 / 3, 1 / 3),
    group(0.25, 0.5),
    group(0.6, 0.1),
    group(0.4, 0.1),
]


def shift(state, pair, w):
    h, r = pair
    mass = state.sum(1)
    return (1 - h) * state + h * ((1 - r) * mass[:, None] * w + r * np.diag(mass))


def step(state, like, pair, w):
    start = shift(state, pair, w)
    prod = np.cumprod(16 * like, axis=0)
    p = np.vstack([np.ones(35), prod[:-1]]) * start.sum(0)
    p /= p.sum(1, keepdims=True)
    end = start * prod[-1]
    total = end.sum()
    return p, end / total, float(-np.log(total))


def loss(s, pair, w):
    value = 0.0
    for p, rows in s:
        state = learn.reset(p, 35)
        for like in rows:
            _, state, score = step(state, like, pair, w)
            value += score
    return float(value / (64 * len(s)))


def calibrate(system, rng):
    s = learn.sample(system[3], system[5], system[6], rng, learn.paths(rng))

    def fit(n):
        return learn.GRID[
            np.argmin(np.array([learn.loss(s, n, p) for p in learn.GRID]).round(13))
        ]

    pair = fit(35)
    scores = [loss(s, pair, w) for w in CAND]
    return {
        "pair": pair,
        "single": fit(22),
        "mix": int(np.argmin(np.round(scores, 13))),
        "scores": scores,
    }


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    first = gen.evidence(net, k, event, obs)
    pre = gen.fit.memory.prefix(tokens[5])
    acts, answers, errors = {}, {}, []
    for name in arms:
        pair = e.pair(name, params)
        w = CAND[
            {"uniform": 0, "equal": 1, "heavy": 2, "mostly_pairs": 4}.get(
                name, params["mix"]
            )
        ]
        if name == "single":
            weights = learn.prior(st[name], first, pair)
        else:
            weights = step(st[name], first, pair, w)[0]
        j, ctx, tab, err = e.act(system, tokens, weights, name, pre)
        errors.append(err)
        rec = z.execute(dev, event, j)
        acts[name] = j
        if ctx is None:
            answers[name] = b.decode(net, rec, tab).round(12)
        else:
            answers[name] = e.route.finish(net, dev.task, rec, ctx)[0]
        likes = gen.evidence(net, k, rec, obs)
        if name == "single":
            st[name] = learn.update(st[name], likes, pair)[0]
        else:
            st[name] = step(st[name], likes, pair, w)[1]
    for mode in ("no_feedback", "external"):
        assert np.array_equal(st[primary], st[mode]) and np.array_equal(
            acts[primary], acts[mode]
        )
        assert np.array_equal(
            e.c.take(answers[primary], dev.task) >= 0,
            e.c.take(answers[mode], dev.task) >= 0,
        )
    return e.grade(dev, answers, acts, primary, max(errors))


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return e.d.report(
        [e.trial(seed, calibrate, ARMS, "memory", block) for seed in seeds], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

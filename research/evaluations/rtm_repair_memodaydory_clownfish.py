"""CLOWNFISH. Preserve the hypotheses until a gated read can vote by uncertainty."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_lungfish as l
import torch

f, D, t, o = l.f, l.D, l.t, l.o
SCALE = 8.0
C = math.pi / 2


def generate(g, n, coupled):
    old = f.rand(g, n, 3)
    index = torch.randint(8, (n, 2), generator=g)
    if coupled:
        index[:, 1] = index[:, 0]
    r = torch.tensor([1, 1, 1, -1, -1, -1, 0, 0], dtype=D)[index]
    rule = torch.cat((r, torch.ones(n, 1, dtype=D)), 1)
    return old, torch.where(rule == 0, f.rand(g, n, 3), old * rule)


def learn(seed, n, coupled):
    g = f.rng(seed)
    source, dest = generate(g, n, coupled)
    y0 = source + 0.5 * f.rand(g, n, 3)
    y1 = dest + 0.5 * f.rand(g, n, 3)
    pi = torch.full((9,), 1 / 9, dtype=D)
    _, mu, var = l.prior(y0, pi)
    v = var + l.NOISE

    logp = -0.5 * (v.log() + (y1[:, None] - mu).square() / v).sum(-1)
    for _ in range(32):
        pi = ((logp + pi.log()).softmax(1).sum(0) + 1) / (n + 9)
    return pi


def probe(env, n, coupled, pi):
    source, w = generate(f.rng(env["wire"]), n, coupled)
    hist = f.rng(env["history"])
    action = f.sign(f.rand(hist, n, 3))
    reward = action * (source + 0.5 * f.rand(hist, n, 3))
    prior = l.prior(action * reward, pi)
    index = l.choose(prior, 4, "adaptive")
    y = torch.zeros(n, dtype=D)
    use = index > 0
    y[use] = w[use, index[use] - 1] + 0.5 * f.rand(f.rng(env["intervene"]), n)[use]
    return l.condition(prior, index, y), index, w


def columns(b):
    return (
        torch.cat((b.mu[:, :, :, None], torch.diag_embed((C * b.var).sqrt())), 3)
        * SCALE
    )


def vote(tap, b, z, cols):
    net, h, step, _ = tap
    n, k = b.p.shape

    def many(x):
        return x.repeat_interleave(k, 0)

    qr = o.g.s.unit(z)
    query = many(step.q)
    query[:, :2] = many(qr)[:, None]
    gate = many(step.gate)
    gate[:, :4] = 1.0

    state = many(step.cache.state)
    state[:, :2] = cols.reshape(n * k, 3, 2, 2).transpose(1, 2)
    slot = step.cache._replace(state=state)
    raw = o.b.raw(step._replace(q=query), slot)
    inp = many(h)
    out = o.g.post(net, 4, inp, gate, raw, Counter())
    return (((out - inp) @ f.read_vector(net, 0)) / 2).reshape(n, k)


def decision(tap, b, z):
    mean = f.dot(b.mu, o.g.s.unit(z)[:, None])
    var = f.dot(b.var, o.g.s.unit(z)[:, None].square())
    direct = (
        mean
        / (mean.square() + C * var + 12 * tap.net.c["rms_norm_eps"] / SCALE**2).sqrt()
    )
    bank = columns(b)
    native = vote(tap, b, z, bank)
    gap = float((direct - native).abs().max())

    def pooled(v):
        return f.sign(f.dot(b.p, v))

    largest = b.p.argmax(1)
    return {
        "adaptive": pooled(native),
        "direct": pooled(direct),
        "probability": l.predict(b, z),
        "mean": f.sign(f.dot(z, b.mean())),
        "mode": f.sign(native[torch.arange(len(b.p)), largest]),
        "erase": pooled(vote(tap, b, z, bank * 0)),
        "invert": pooled(vote(tap, b, z, -bank)),
    }, gap


def evaluate(env, coupled, n=256, cal=256, tr=512, va=128, steps=t.STEPS):
    stack = o.t.make(env["net"])
    u, v = f.rule(env["rule"])
    rule = 1.15 * u, v
    weights, _, key, _ = t.train(
        t.data(stack, rule, env["train"], tr),
        t.data(stack, rule, env["valid"], va),
        steps,
    )
    pi = learn(env["paired"], cal, coupled)
    post, action, w = probe(env, n, coupled, pi)
    generator = f.rng(env["question"])
    cache = f.prefix(stack, n)
    last = None
    rows = []
    correct = []
    err = 0.0
    for _ in range(4):
        x = f.rand(generator, n, 8)
        prev = x * 0 if last is None else last["input"]

        cache, taps, features, last = t.live(stack, cache, x, last)
        z = t.learned(features, weights, key)
        row, error = decision(taps[key + "_0"], post, z)
        err = max(err, error)
        rows.append(row)
        correct.append(f.sign(f.dot(f.response(rule, x, prev), w)))
    pred = {k: torch.stack([z[k] for z in rows], 1) for k in rows[0]}
    truth = torch.stack(correct, 1)
    metrics = l.metric(pred, truth, {k: action for k in pred})
    return {
        "seeds": env,
        "position": key,
        "prior": pi.tolist(),
        "coupled": coupled,
        "max_abs": err,
        "results": {"4": {"arms": metrics}},
    }


def report(rows):
    total = l.summary(rows, 4)
    return {
        "rows": rows,
        "summary": total,
        "coupled": l.summary(rows[:8], 4),
        "independent": l.summary(rows[8:], 4),
        "max_abs": max(r["max_abs"] for r in rows),
        "passed_mean": min(total["mean"]["gap8"], total["mean"]["loo8"]) > 0,
        "note": "Every policy observes the same one chosen response per tool or none. Scores use nine separate temporary writes, 12 numbers each. Projection uses a dedicated normalized query, unit gate in the first group and a read before the subsequent MLP. Adaptive denotes the native approximation. Fixed and lost are individual answers. Four questions share a tool, coupling regimes share no tools.",
    }


if __name__ == "__main__":
    schedule = l.plan(2510001)
    o.t.setup()
    print(
        json.dumps(
            report([evaluate(e, i < 8) for i, e in enumerate(schedule)]),
            sort_keys=True,
            allow_nan=False,
        )
    )

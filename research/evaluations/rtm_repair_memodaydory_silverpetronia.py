"""Commit each action at the appropriate information boundary, then revise in order."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_plumfalcon as late
import rtm_repair_memodaydory_sageavocet as g
import rtm_repair_memodaydory_willowsiskin as stream
import torch

b, z, l, a = g.b, g.z, g.l, g.a
h, d, c, f = b.h, b.d, b.c, b.f
SEEDS = range(98701001, 98701005)
N = 16
ARMS = (
    "early",
    "external",
    "block",
    "age",
    "past",
    "reverse",
    "remove",
    "output",
    "adapter",
    "raw",
    "sign",
    "wait",
    "waitraw",
)
RATES = np.array([[0.79, 0.75], [0.39, 0.26]])
DUE = np.array([1.0, 0.86, 0.66])
PATHS = (
    (0, 2),
    (2, 0),
    (2, 1),
    (1, 2),
    (0, 1),
    (1, 0),
    (4, 3),
    (3, 5),
    (5, 4),
    (2, 6),
    (0, 7),
    (5, 1),
)


def train(rng):
    rates = (1 + (rng.random((144, 2, 2)) < RATES).sum(0)) / 146

    def rate(v):
        return (1 + (rng.random(1728) < v).sum()) / 1730

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.235),
        1 - 2 * rate(0.14),
        rate(0.26),
        rate(0.19),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.155)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.26)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.19).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.235), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.14),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.235),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    src = np.where(modes[:, None] == 6, np.roll(sign, 1, axis=1), sign)
    src *= np.where(modes[:, None] == 7, 1 - 2 * b[:, None], 1)
    g = np.where(
        r == 0,
        c.drawsign(rng, shape),
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.155),
    )
    return v, g


def start(rng, v):
    n = len(v.task)
    i = rng.integers(4, size=n)
    j = (i + rng.integers(1, 4, size=n)) % 4
    return f.p.Event(
        v.history,
        2 * i,
        c.observe(v, 2 * i),
        2 * j + 1,
        np.full(n, c.CANCEL),
        DUE[v.task[:, 0]],
    )


def links(rng):
    return np.array(
        [[1] * 4, [0] * 4, [-1] * 4, [1, 0, -1, 1], [-1, -1, 0, 1], [0, 1, -1, 0]]
    )[:, rng.permutation(4)]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 48, wires, u)
    pre = start(rng, old)
    return z.execute(old, pre, pre.j), g


def batch(system, rng, mode):
    base, _head, D, _net, _rho, _k, wires = system
    v, obs = draw(rng, N, wires, mode)
    event = start(rng, v)
    x, _ = l.extended(rng, obs, 8)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    args, plain = a.layer_inputs(base, x)
    return v, obs, event, x, cue, args, plain


def tables(kernel, weights, obs):
    tab = weights @ kernel[15].T
    return np.take_along_axis(tab, 15 ^ f.index(obs)[:, None] ^ np.arange(16), 1)


def tree(tab, cue):
    m = b.m
    mom = tab @ m.FEATURES
    mu = mom[:, :4]
    single = (1 + mu[:, None] * m.S) / 2
    pair = (
        1
        + mu[:, None, m.I] * m.S[:, m.I]
        + mu[:, None, m.J] * m.S[:, m.J]
        + mom[:, None, 4:] * m.PRODUCT
    ) / 4
    info = (
        tab[:, :, None] * np.log(pair / (single[:, :, m.I] * single[:, :, m.J]))
    ).sum(1)
    edges = m.TREES[info[:, m.TREES].sum(-1).round(13).argmax(-1)]
    z = cue[:, None] * mu[:, None] * m.S
    val = (1 + z).prod(2) / 16
    ix = np.arange(len(tab))[:, None]
    for j in range(3):
        edge = edges[:, j, None]
        left = m.I[edge]
        right = m.J[edge]
        u = np.take_along_axis(z, left[:, None], 2)[:, :, 0]
        v = np.take_along_axis(z, right[:, None], 2)[:, :, 0]
        interaction = (
            cue[ix, left]
            * cue[ix, right]
            * mom[ix, 4 + edge]
            * m.PRODUCT[:, edge[:, 0]].T
        )
        val *= (1 + u + v + interaction) / ((1 + u) * (1 + v))
    return val


def mode(name):
    if name in ("block", "past", "remove"):
        return "fixed"
    if name in ("wait", "waitraw"):
        return "wait"
    if name == "age":
        return "age"
    return "early"


def priors(name, w, p, first, anchor):
    return stream.trust(p if name == "past" else w, anchor, first, mode(name))


def channel(system, tokens, weights, name):
    _v, obs, _event, x, cue, args, plain = tokens
    base, head, _D, _net, rho, k, _wires = system
    if name in ("raw", "waitraw"):
        return tables(k, weights, obs), 0.0
    if name == "adapter":
        return tree(weights @ k[15].T, cue.numpy()), 0.0
    if name == "remove":
        return np.full((len(x), 16), 1 / 16), 0.0
    r = b.vec(rho * (weights @ f.R))
    if name == "sign":
        return b.probs((r * cue).numpy()), 0.0
    reads, _, u, _, direction, _ = late.relay(
        args,
        -r if name == "reverse" else r,
        0.25,
        "external" if name == "external" else "internal",
    )
    logits = a.replay(base, x, reads) @ head
    err = float((logits - plain @ head).abs().max())
    assert err < 1e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    value = late.m.amplitude(u, direction).squeeze(-1) * cue
    return b.probs(value.numpy()), err


def block(system, tokens, st, p, anchor, arms=ARMS, prior_fn=priors, primary="early"):
    v, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = b.e.likelihood(net, kernel, event, obs)
    out, act, errors = {}, {}, []
    for name in arms:
        weights = prior_fn(name, st[name], p, first, anchor)
        tab, err = channel(system, tokens, weights, name)
        errors.append(err)
        j = event.j if name == "output" else b.actions(net, event, v, tab)
        record = z.execute(v, event, j)
        out[name] = b.decode(net, record, tab)
        act[name] = j
        if name not in ("remove", "past"):
            joint = b.e.likelihood(net, kernel, record, obs)
            st[name] = g.update(st[name], joint, anchor)
    assert np.array_equal(st[primary], st["external"])
    row = g.o.compare(v, out, act, primary)
    truth, side, seen = c.query(v, v.task)

    def good(vv):
        ok = (c.infer(c.take(vv, v.task), side, seen) == truth).all(-1)
        return ok.reshape(4, 4, 4).sum((1, 2)).tolist()

    row.update(parts={k: good(val) for k, val in out.items()}, error=max(errors))
    return row


def assess(system, rng, u, shift, arms=ARMS, prior_fn=priors, primary="early"):
    net, _, k, wires = system[3:]
    old, g0 = history(rng, wires, u)
    p = b.s.trust(net, k, old, g0)
    anchor = g.reset(p)
    st = dict.fromkeys(arms, p)
    stable, duration = rng.integers(1, 4, 2).tolist()

    def step(state, tokens):
        return block(system, tokens, state, p, anchor, arms, prior_fn, primary)

    prefix = [
        step(st, batch(system, rng, mode)) for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for _ in range(2):
        other = copy.deepcopy(rng)
        after = batch(system, rng, u)
        stay = batch(system, other, shift)
        assert np.array_equal(after[2].y, stay[2].y) and np.array_equal(
            after[0].task, stay[0].task
        )
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    result = g.o.total(groups[:2])
    result.update(
        phases=[prefix[0], prefix[stable], *groups], timing=[stable, duration]
    )
    return result


def trial(seed, run=assess):
    rng = np.random.default_rng(seed)
    system = setup(seed, rng)
    with torch.no_grad():
        return [run(system, rng, u, v) for u, v in PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "early", 2 * N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

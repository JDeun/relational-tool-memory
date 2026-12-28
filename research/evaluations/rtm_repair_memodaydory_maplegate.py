"""Let a past relation change an actual later state used to select a second action."""

import json

import numpy as np
import rtm_repair_memodaydory_copperweaver as w
import rtm_repair_memodaydory_merlotjay as cost
import torch

b = w.b
h, d, c, f = b.h, b.d, b.c, b.f
SEEDS = range(94901001, 94901005)
N = 96
RATES = np.array([[0.78, 0.76], [0.41, 0.32]])
DUE = np.array([1.0, 0.83, 0.71])
PATHS = h.PATHS + ((6, 6), (7, 7))


def train(rng):
    rates = (1 + (rng.random((144, 2, 2)) < RATES).sum(0)) / 146

    def rate(v):
        return (1 + (rng.random(1728) < v).sum()) / 1730

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.245),
        1 - 2 * rate(0.145),
        rate(0.27),
        rate(0.17),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.16)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.27)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.17).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.245), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.145),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.245),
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
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.16),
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


def execute(v, r, j):
    assert np.all(r.i // 2 != j // 2)
    return r._replace(j=j, z=c.observe(v, j, r.due))


def past(rng, wires, a, b):
    cut = int(rng.integers(9, 40))
    v, g = draw(rng, 48, wires, np.where(np.arange(48) < cut, a, b))
    return v, g, start(rng, v)


def future(rng, wires, b, n):
    v, g = draw(rng, n, wires, b)
    return v, g, start(rng, v)


def links(rng):
    return np.array(
        [[1] * 4, [0] * 4, [-1] * 4, [0, 0, -1, -1], [1, -1, 0, -1], [-1, 0, 1, 1]]
    )[:, rng.permutation(4)]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def cues(rng, base, D, obs):
    x, y = b.i.inputs(rng, obs)
    h0 = base.layer(x, 0)
    cue = (h0[:, -1] @ D).sign()
    token = base.layer(h0, 1)
    return token, y, cue


def memory(net, k, rho, g, log):
    prob = b.s.trust(net, k, log, g)
    return prob, b.vec(rho * (prob @ f.R))


def evidence(x, normal, q, j, ridge=1.0e-12):
    # No relation argument: the two hidden states and current query suffice.
    dy = w.read(x - normal, q)
    return ((dy * j).sum(-1) / (j.square().sum(-1) + ridge)).clamp(-0.999999, 0.999999)


def unit_response(p):
    return w.read(w.propagate(p)[:, -1], p.q[:, 3])


def gain(j, ridge=1.0e-12):
    zz = j.square().sum(-1)
    return zz / (zz + ridge)


def reference(weights, obs, cue, r, k):
    tab = b.s.table(k, weights)
    return {
        "adapter": cost.tree(tab, cue.numpy()),
        "raw": tab[15 ^ f.index(obs)[:, None] ^ np.arange(16)],
        "direct": b.probs(obs * r.numpy()),
        "sign": b.probs((r * cue).numpy()),
        "remove": np.full((len(obs), 16), 1 / 16),
    }


def decisions(net, v, r, tables):
    chosen = {k: b.actions(net, r, v, table) for k, table in tables.items()}
    records = {k: execute(v, r, j) for k, j in chosen.items()}
    scores = {k: b.decode(net, records[k], table) for k, table in tables.items()}
    return chosen, records, scores


def assess(system, rng, u, m):
    base, head, D, net, rho, k, wires = system
    old, g, prev = past(rng, wires, u, m)
    history = execute(old, prev, prev.j)
    weight, r = memory(net, k, rho, g, history)
    v, obs, event = future(rng, wires, m, N)
    x, y, cue = cues(rng, base, D, obs)
    p = w.capture(base, x)
    normal = w.tail(p, p.normal)[0]
    state = w.write(p, r)
    final = w.tail(p, state)[0]
    j = unit_response(p)
    query = cue[..., None] * p.q[:, 3]

    def tool(s):
        z = evidence(s, normal, query, j)
        return b.probs(z.numpy())

    raw = evidence(final, normal, query, j)
    external = gain(j) * (cue * r)
    err = float((raw - external).abs().max())
    tables = reference(weight, obs, cue, r, k)
    tables.update(
        recurrent=tool(final),
        external=b.probs(external.numpy()),
        reverse=tool(w.tail(p, w.write(p, -r))[0]),
    )

    def replay(insert):
        after = w.tail(p, insert)[0]
        gen = w.patch(base, x, p, insert, after)[:, -1] @ head
        return tool(after), gen

    tables["erase"], plain = replay(p.normal.clone())
    tables["transplant"], general = replay(state.clone())
    torch.testing.assert_close(plain, p.full[:, -1] @ head, atol=1e-10, rtol=0)
    assert torch.equal(general, w.patch(base, x, p, state, final)[:, -1] @ head)
    act, logs, out = decisions(net, v, event, tables)
    out["output"] = b.decode(net, execute(v, event, event.j), tables["recurrent"])

    def answer(z):
        return c.infer(c.take(z, v.task), *c.query(v, v.task)[1:])

    def flips(z, u):
        return int(((c.take(z, v.task) >= 0) != (c.take(u, v.task) >= 0)).sum())

    for a, t in (("transplant", "recurrent"), ("erase", "remove")):
        assert np.array_equal(act[a], act[t]) and np.array_equal(out[a], out[t])
    pos = np.flatnonzero(history.y)[-1]

    def edit(code):
        val = history.y.copy()
        val[pos] = code
        wt, rnew = memory(net, k, rho, g, history._replace(y=val))
        z = w.write(p, rnew)
        tail = w.tail(p, z)[0]
        logits = w.patch(base, x, p, z, tail)[:, -1] @ head
        value = b.decode(net, logs["recurrent"], tool(tail))
        return (
            wt.tobytes(),
            z.numpy().tobytes(),
            tail.numpy().tobytes(),
            logits.numpy().tobytes(),
            value.tobytes(),
            answer(value).tobytes(),
        ), value

    start = history.y[pos]
    src, bad, drop, reapply, back = [
        edit(code) for code in (start, -start, c.CANCEL, -start, start)
    ]
    assert src[0] == back[0] and bad[0] == reapply[0] and drop[0] == edit(c.CANCEL)[0]
    assert np.array_equal(src[1], out["recurrent"])
    counts = [
        int((plain.sign() == y).sum()),
        int((general.sign() == y).sum()),
        int((general.sign() != plain.sign()).sum()),
        flips(bad[1], src[1]),
        flips(drop[1], src[1]),
        int((gain(j) < 0.5).sum()),
    ]
    diff = {
        k: [int((v1 != act["recurrent"]).sum()), flips(out[k], out["recurrent"])]
        for k, v1 in act.items()
    }
    return {
        "scores": h.grade(v, out, "adapter"),
        "error": err,
        "counts": counts,
        "diff": diff,
    }


def trial(seed, run=assess):
    rng = np.random.default_rng(seed)
    system = setup(seed, rng)
    with torch.no_grad():
        return [run(system, rng, u, v) for u, v in PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "recurrent", N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

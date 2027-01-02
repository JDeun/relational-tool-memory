"""Delay a tool read and quantify the survival of a single changed write."""

import json

import numpy as np
import rtm_repair_memodaydory_whitecedar as l
import torch

b, w, z = l.b, l.w, l.z
h, d, c, f = b.h, b.d, b.c, b.f
SEEDS = range(96701001, 96701004)
RATES = np.array([[0.84, 0.70], [0.34, 0.29]])
DUE = np.array([1.0, 0.78, 0.62])
PATHS = h.PATHS + ((6, 6), (7, 7))


def train(rng):
    rates = (1 + (rng.random((144, 2, 2)) < RATES).sum(0)) / 146

    def rate(v):
        return (1 + (rng.random(1728) < v).sum()) / 1730

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.21),
        1 - 2 * rate(0.16),
        rate(0.23),
        rate(0.18),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.13)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.23)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.18).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.21), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.16),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.21),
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
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.13),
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
        [[1] * 4, [0] * 4, [-1] * 4, [1, 1, 0, -1], [0, -1, 0, 1], [-1, 1, -1, 0]]
    )[:, rng.permutation(4)]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 48, wires, u)
    pre = start(rng, old)
    return z.execute(old, pre, pre.j), g


def layer_inputs(base, x):
    data = []

    def capture(*args):
        data.append(l.prepare(*args))
        return w.recurrent(*args)

    y = w.Dory(base.c, base.w, capture).layer(x, 2)
    return data[0], y


def replay(base, x, reads):
    return w.Dory(base.c, base.w, lambda *args: reads).layer(x, 2)


def unit(args):
    q, k, _v, g, beta = args
    u = k[:, 2, 2]
    u = u - l.along(u, q[:, 2])
    for t in range(3, len(q[0])):
        u = u * g[:, t, :, None]
        for j in range(3):
            key = k[:, t, j]
            u = u - key * (beta[:, t, j, :, None] * l.dot(key, u))
        u = u - l.along(u, q[:, t])
    return u


def evidence(u, a, unit, cue):
    amp = l.dot(a, a)
    value = (l.dot(u, unit) * amp) / (l.dot(unit, unit) * amp + 1e-12)
    return (value.squeeze(-1) * cue).clamp(-0.98, 0.98)


def storage(kind):
    def cast(t):
        return t.to(torch.float32 if kind == "factor32" else torch.bfloat16).double()

    def convert(s, u, a):
        return (cast(s) if kind == "full" else s), cast(u), cast(a)

    return convert if kind in ("full", "factor16", "factor32") else None


def assess(system, record, g, v, event, obs, rng, length):
    base, head, D, net, rho, k, _wires = system
    x, _y = l.extended(rng, obs, length)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    data, orig = layer_inputs(base, x)
    direction = unit(data)

    def predict(hist, kind):
        _weights, r = z.memory(net, k, rho, g, hist)
        reads, s, u, a, _ = l.run(
            data,
            r,
            int(kind != "linear"),
            "external" if kind == "external" else "internal",
            storage(kind),
        )
        val = evidence(u, a, direction, cue)
        logits = replay(base, x, reads) @ head
        return b.probs(val.numpy()), (s, u, a, logits), val

    tables = {}
    counts = {}
    for name in ("internal", "external", "linear", "full", "factor16", "factor32"):
        tab, state, val = predict(record, name)
        tables[name] = tab
        if name == "internal":
            reference = val
        counts[name] = [
            int((state[-1].sign() != (orig @ head).sign()).sum()),
            int((abs(val) < 1.0e-4).sum()),
        ]
        if name == "external":
            err = float((reference - val).abs().max())
            assert err < 1.0e-10
    _, r = z.memory(net, k, rho, g, record)
    tables.update(
        sign=b.probs((r * cue).numpy()), remove=np.full((len(obs), 16), 1 / 16)
    )
    acts, logs, out = z.decisions(net, v, event, tables)

    def flips(x):
        return int(
            ((c.take(x, v.task) >= 0) != (c.take(out["internal"], v.task) >= 0)).sum()
        )

    diff = {
        k: [int((j != acts["internal"]).sum()), flips(out[k])] for k, j in acts.items()
    }
    assert diff["external"] == [0, 0]
    pos = np.flatnonzero(record.y)[-1]

    def edit(code):
        copy = record.y.copy()
        copy[pos] = code
        tab, state, _ = predict(record._replace(y=copy), "internal")
        value = b.decode(net, logs["internal"], tab)
        ans = c.infer(c.take(value, v.task), *c.query(v, v.task)[1:])
        return [t.numpy().tobytes() for t in state] + [
            value.tobytes(),
            ans.tobytes(),
        ], flips(value)

    old = record.y[pos]
    init, mod, off, reapply, release, restore = [
        edit(code) for code in (old, -old, c.CANCEL, -old, c.CANCEL, old)
    ]
    assert init == restore and mod == reapply and off == release and not init[1]
    return {
        "scores": h.grade(v, out, "remove"),
        "diff": diff,
        "counts": counts,
        "error": err,
        "edits": [mod[1], off[1]],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = setup(seed, rng)
    rows = []
    with torch.no_grad():
        for m in (2, 1):
            record, g = history(rng, system[-1], 2)
            v, obs = draw(rng, 64, system[-1], m)
            event = start(rng, v)
            for length in (4, 8, 16, 32):
                rows.append(assess(system, record, g, v, event, obs, rng, length))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

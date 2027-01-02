"""Relation-conditioned hidden computation in the miniature Dory MLP."""

import json

import numpy as np
import rtm_repair_memodaydory_alderpipit as prev
import torch

i, t, m, s, h, c, f, d, e = (
    prev.i,
    prev.t,
    prev.m,
    prev.s,
    prev.h,
    prev.c,
    prev.f,
    prev.d,
    prev.e,
)
vec = i.j.vec
SEEDS = range(93101001, 93101005)
N = 96
RATES = np.array([[0.82, 0.72], [0.37, 0.28]])
DUE = np.array([1.0, 0.81, 0.68])
PATHS = h.PATHS + ((6, 6), (7, 7))


def train(rng):
    rates = (1 + (rng.random((144, 2, 2)) < RATES).sum(0)) / 146

    def rate(v):
        return (1 + (rng.random(1728) < v).sum()) / 1730

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.22),
        1 - 2 * rate(0.12),
        rate(0.29),
        rate(0.21),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.14)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.29)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.21).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.22), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.12),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.22),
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
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.14),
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
        [[1] * 4, [0] * 4, [-1] * 4, [1, 0, -1, 0], [1, -1, 1, 0], [-1, -1, 0, 1]]
    )[:, rng.permutation(4)]


P = "model.layers.1."


def trunk(net, x):
    return net.layer(x, 0)


def join(h, last):
    return torch.cat([h[:, :-1], last[:, None]], 1)


def components(net, h):
    return (
        net.norm(h) * net.w[P + "norm.weight"],
        net.w[P + "mixer.up_proj.weight"],
        net.w[P + "mixer.down_proj.weight"],
    )


def activation(net, h, r, A, mode):
    u, up, down = components(net, h)
    w = 2 * (r @ A).tanh()
    y = (
        u
        if mode in ("out_add", "out_mul")
        else join(u, u[:, -1] + w if mode == "add" else u[:, -1] * (1 + w))
    )
    z = y @ up.T
    block = h + z.relu().square() @ down.T
    return block, z[:, -1] > 0, w


def finish(net, block, w, mode):
    x = net.layer(block, 2)[:, -1]
    if mode == "out_add":
        return x + w
    if mode == "out_mul":
        return x * (1 + w)
    return x


def expand(net, h, r, A):
    # Distribute the gate into the columns of the first weight matrix.
    u, up, down = components(net, h)
    base = net.layer(h, 1)
    scaled = up[None, :, :] * (1 + 2 * (r @ A).tanh())[:, None, :]
    z = torch.bmm(scaled, u[:, -1, :, None]).squeeze(-1)
    return join(base, h[:, -1] + z.relu().square() @ down.T)


class Experiment:
    modes = ("inside", "add", "out_add", "out_mul")
    main = "inside"

    def __init__(self, seed, rng):
        self.system = i.fit(seed, rng)
        self.base, self.head, self.decoders = self.system
        self.model, self.rho = train(rng)
        self.kernel = f.kernel(self.rho)
        self.wires = links(rng)
        self.params = {}

    def block(self, x, r, A, mode):
        return activation(self.base, x, r, A, mode)

    def expand(self, x, r, A):
        return expand(self.base, x, r, A)

    def train(self, rng):
        x, y = i.j.queries(rng, 4096)
        pairs = vec(rng.uniform(-1.0, 1.0, size=(len(x), 4)))
        target = self.rho * pairs * y[:, :4]
        z = trunk(self.base, x)
        batches = torch.as_tensor(rng.integers(len(x), size=(128, 64)))
        init = vec(rng.normal(0, 0.08, (8, 4)))
        for mode in self.modes:
            A = init.T.clone().contiguous().requires_grad_()
            B = init.clone().requires_grad_()
            opt = torch.optim.Adam([A, B], lr=0.035)
            for ix in batches:
                opt.zero_grad(set_to_none=True)
                block, _, w = self.block(z[ix], pairs[ix], A, mode)
                scores = (finish(self.base, block, w, mode) @ B).tanh()
                (scores - target[ix]).square().mean().backward()
                opt.step()
            self.params[mode] = (A.detach(), B.detach())

    def general(self, rng):
        x, y = i.j.queries(rng, 512)
        h = trunk(self.base, x)
        plain = i.j.forward(self.base, x) @ self.head
        a, _ = self.params[self.main]
        v, _, _ = self.block(h, torch.zeros_like(y[:, :4]), a, self.main)
        out = self.base.layer(v, 2)[:, -1] @ self.head
        torch.testing.assert_close(out, plain, atol=1e-12, rtol=0)
        return [
            int((out.sign() == y).sum()),
            int((plain.sign() == y).sum()),
            float((out - plain).abs().max()),
        ]


def probs(z):
    return ((1 + f.S[None] * z[:, None, :]) / 2).prod(2)


def actions(net, r, dev, p):
    post = d.norm(e.posterior(net, r)[1] * p[:, d.U])
    return t.choose(r, t.utility(post, dev.task, net, t.possible(net, r)))


def decode(net, record, p):
    return d.norm(e.posterior(net, record)[1] * p[:, d.U]) @ net.target[e.FLIP]


def context(suite, rng, a, b):
    old, g, start0 = past(rng, suite.wires, a, b)
    ledger = execute(old, start0, start0.j)
    past_x, _ = i.inputs(rng, g)
    first = (trunk(suite.base, past_x)[:, -1] @ suite.decoders[0]).sign().numpy()
    dev, obs, r = future(rng, suite.wires, b, N)
    x, y = i.inputs(rng, obs)
    h0 = trunk(suite.base, x)
    return ledger, g, first, dev, obs, r, h0, y


def assess(suite, rng, a, b):
    ledger, g, first, v, obs, r, h0, y = context(suite, rng, a, b)
    net, k, base = suite.model, suite.kernel, suite.base
    mode = suite.main
    A, B = suite.params[mode]

    def memory(record):
        return s.trust(net, k, record, first)

    def means(w):
        return vec(np.broadcast_to(w @ f.R, (N, 4)).copy())

    weights = memory(ledger)
    rel = means(weights)
    cue = (h0[:, -1] @ suite.decoders[0]).sign().numpy()
    mem, idx, _ = prev.write(s.table(k, weights), cue)
    raw = s.trust(net, k, ledger, g)
    tables = {
        "adapter": prev.restore(mem, idx),
        "raw": s.table(k, raw)[15 ^ f.index(obs)[:, None] ^ np.arange(16)],
        "marginal": probs(obs * (suite.rho * (raw @ f.R))),
        "remove": np.full((N, 16), 1 / 16),
    }

    def onward(block, w, method, head):
        return (finish(base, block, w, method) @ head).tanh().numpy()

    def candidate(block):
        return probs(onward(block, None, mode, B))

    neutral = base.layer(h0, 1)
    original = base.layer(neutral, 2)[:, -1] @ suite.head
    errors = {}
    ref = suite.rho * (weights @ f.R) * obs
    for method, (a0, b0) in suite.params.items():
        block, _, w = suite.block(h0, rel, a0, method)
        z = onward(block, w, method, b0)
        errors[method] = float(((z - ref) ** 2).mean())
        tables[method] = probs(z)
    mod, mask, _gate = suite.block(h0, rel, A, mode)
    zero, m0, _ = suite.block(h0, rel * 0, A, mode)
    reverse, _, _ = suite.block(h0, -rel, A, mode)
    bridge = suite.expand(h0, rel, A)
    tables.update(
        zero=candidate(zero), reverse=candidate(reverse), external=candidate(bridge)
    )
    # Replace the entire mediator before the next linear attention block.
    patch = mod.clone()
    patch[:, -1] = neutral[:, -1]
    transplant = neutral.clone()
    transplant[:, -1] = mod[:, -1]
    tables.update(patch=candidate(patch), transplant=candidate(transplant))
    changed = base.layer(mod, 2)[:, -1] @ suite.head
    selected = {key: actions(net, r, v, p) for key, p in tables.items()}
    logs = {key: execute(v, r, j) for key, j in selected.items()}
    out = {key: decode(net, logs[key], p) for key, p in tables.items()}

    def answer(z):
        return c.infer(c.take(z, v.task), *c.query(v, v.task)[1:])

    maxerr = max(float((mod - bridge).abs().max()), float((zero - neutral).abs().max()))
    for name, alt in (("zero", "patch"), (mode, "transplant"), (mode, "external")):
        assert np.array_equal(selected[name], selected[alt])
        assert np.array_equal(answer(out[name]), answer(out[alt]))
        maxerr = max(maxerr, float(abs(out[name] - out[alt]).max()))
    assert maxerr < 1.0e-10
    assert torch.equal(neutral, patch) and torch.equal(mod, transplant)
    # A late edit changes evidence, never the executed command or its result.
    pos = np.flatnonzero(ledger.y)[-1]

    def edit(code):
        obs = ledger.y.copy()
        obs[pos] = code
        w = memory(ledger._replace(y=obs))
        state, _, _ = suite.block(h0, means(w), A, mode)
        z = decode(net, logs[mode], candidate(state))
        return (
            w.tobytes(),
            state.numpy().tobytes(),
            z.tobytes(),
            answer(z).tobytes(),
        ), z

    old = ledger.y[pos]
    source, edited, cancel, again, back = [
        edit(value) for value in (old, -old, c.CANCEL, -old, old)
    ]
    assert (
        source[0] == back[0]
        and edited[0] == again[0]
        and cancel[0] == edit(c.CANCEL)[0]
    )
    assert np.array_equal(out[mode], source[1])

    def diff(z, q):
        return int(((c.take(z, v.task) >= 0) != (c.take(q, v.task) >= 0)).sum())

    return {
        "scores": h.grade(v, out, "adapter"),
        "mse": errors,
        "error": maxerr,
        "actions": {
            key: int((selected[mode] != j).sum()) for key, j in selected.items()
        },
        "counts": [
            int((mask != m0).sum()),
            int((original.sign() == y).sum()),
            int((changed.sign() == y).sum()),
            diff(edited[1], source[1]),
            diff(out[mode], out["zero"]),
            int((original.sign() != changed.sign()).sum()),
            diff(cancel[1], source[1]),
        ],
    }


def trial(seed, kind):
    rng = np.random.default_rng(seed)
    suite = kind(seed, rng)
    suite.train(rng)
    with torch.no_grad():
        general = suite.general(rng)
        return [dict(assess(suite, rng, a, b), general=general) for a, b in PATHS]


def study(seeds=SEEDS, kind=Experiment):
    torch.set_num_threads(1)
    return h.report([trial(z, kind) for z in seeds], seeds, kind.main, N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

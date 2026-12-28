"""Test whether the change in a layer is a better tool signal than its total state."""

import json

import numpy as np
import rtm_repair_memodaydory_fireplover as b
import torch

SEEDS = range(93301001, 93301005)
EPS = 1 / 32
N = b.N


def projected(x, up, down):
    return (x @ up.T).relu().square() @ down.T


class Centered(b.Experiment):
    main = "both"
    modes = ("both", "input", "residual", "post")

    def state(self, h, r, A, mode, external=False):
        u, up, down = b.components(self.base, h)
        w = EPS * (r @ A).tanh()
        x = h[:, -1]
        u = u[:, -1]
        if mode == "post":
            return (x + projected(u, up, down)) * (1 + w)
        if external:
            assert mode == self.main
            z = u @ up.T + (u * w) @ up.T
            return x + x * w + z.relu().square() @ down.T
        if mode != "input":
            x = x * (1 + w)
        if mode != "residual":
            u = u * (1 + w)
        return x + projected(u, up, down)

    def read(self, x, y, B):
        return (((x - y) / EPS) @ B).tanh()

    def signal(self, h):
        return self.base.layer(h, 1)[:, -1]

    def block(self, x, r, A, mode):
        return b.join(self.base.layer(x, 1), self.state(x, r, A, mode)), None, None

    def train(self, rng):
        x, y = b.i.j.queries(rng, 4096)
        pairs = b.vec(rng.uniform(-1.0, 1.0, size=(len(x), 4)))
        target = self.rho * pairs * y[:, :4]
        z = b.trunk(self.base, x)
        plain = self.signal(z)
        batches = torch.as_tensor(rng.integers(len(x), size=(128, 64)))
        init = b.vec(rng.normal(0, 0.08, (8, 4)))
        for mode in self.modes:
            A = init.T.clone().contiguous().requires_grad_()
            B = init.clone().requires_grad_()
            opt = torch.optim.Adam([A, B], lr=0.035)
            for ix in batches:
                opt.zero_grad(set_to_none=True)
                state = self.state(z[ix], pairs[ix], A, mode)
                scores = self.read(state, plain[ix], B)
                (scores - target[ix]).square().mean().backward()
                opt.step()
            self.params[mode] = (A.detach(), B.detach())

    def param(self, mode):
        return self.params[mode]

    def rel(self, weights):
        return b.vec(np.broadcast_to(weights @ b.f.R, (N, 4)).copy())

    def general_state(self, h, state, neutral):
        return b.join(neutral, state)


def tables(suite, h, obs, ledger, g, weights):
    net, k = suite.model, suite.kernel
    cue = (h[:, -1] @ suite.decoders[0]).sign().numpy()
    mem, idx, _ = b.prev.write(b.s.table(k, weights), cue)
    raw = b.s.trust(net, k, ledger, g)
    return {
        "adapter": b.prev.restore(mem, idx),
        "raw": b.s.table(k, raw)[15 ^ b.f.index(obs)[:, None] ^ np.arange(16)],
        "marginal": b.probs(obs * (suite.rho * (raw @ b.f.R))),
        "remove": np.full((N, 16), 1 / 16),
    }


def assess(suite, rng, a, v):
    ledger, g, first, dev, obs, r, h, y = b.context(suite, rng, a, v)
    net, k, base = suite.model, suite.kernel, suite.base
    mode = suite.main

    def memory(row):
        return b.s.trust(net, k, row, first)

    weights = memory(ledger)
    rel = suite.rel(weights)
    distributions = tables(suite, h, obs, ledger, g, weights)
    plain = suite.signal(h)
    neutral = base.layer(h, 1)
    ideal = suite.rho * (weights @ b.f.R) * obs
    errors = {}
    for name in suite.modes:
        A, B = suite.param(name)
        state = suite.state(h, rel, A, name)
        value = suite.read(state, plain, B).numpy()
        errors[name] = float(((value - ideal) ** 2).mean())
        distributions[name] = b.probs(value)
    A, B = suite.param(mode)

    def new(z):
        return suite.state(h, z, A, mode)

    def law(x):
        return b.probs(suite.read(x, plain, B).numpy())

    mod, zero, rev = new(rel), new(0 * rel), new(-rel)
    external = suite.state(h, rel, A, mode, True)
    restored = mod.clone()
    restored.copy_(plain)
    copy = plain.clone()
    copy.copy_(mod)
    distributions.update(
        zero=law(zero),
        patch=law(restored),
        transplant=law(copy),
        reverse=law(rev),
        external=law(external),
    )

    def general(block):
        return (base.layer(block, 2)[:, -1] @ suite.head).sign()

    normal = general(neutral)
    changed = general(suite.general_state(h, mod, neutral))
    selected = {key: b.actions(net, r, dev, p) for key, p in distributions.items()}
    logs = {key: b.execute(dev, r, j) for key, j in selected.items()}
    out = {key: b.decode(net, logs[key], p) for key, p in distributions.items()}

    def answer(z):
        return b.c.infer(b.c.take(z, dev.task), *b.c.query(dev, dev.task)[1:])

    err = max(float((external - mod).abs().max()), float((zero - plain).abs().max()))
    for key, alt in (("zero", "patch"), (mode, "transplant"), (mode, "external")):
        assert np.array_equal(selected[key], selected[alt])
        assert np.array_equal(answer(out[key]), answer(out[alt]))
        err = max(err, float(abs(out[key] - out[alt]).max()))
    assert err < 1e-10
    pos = np.flatnonzero(ledger.y)[-1]

    def edit(value):
        u = ledger.y.copy()
        u[pos] = value
        w = memory(ledger._replace(y=u))
        state = new(suite.rel(w))
        z = b.decode(net, logs[mode], law(state))
        return (
            w.tobytes(),
            state.numpy().tobytes(),
            z.tobytes(),
            answer(z).tobytes(),
        ), z

    old = ledger.y[pos]
    src, bad, drop, again, back = [edit(i) for i in (old, -old, b.c.CANCEL, -old, old)]
    assert src[0] == back[0] and bad[0] == again[0] and drop[0] == edit(b.c.CANCEL)[0]
    assert np.array_equal(out[mode], src[1])

    def diff(z, q):
        return int(((b.c.take(z, dev.task) >= 0) != (b.c.take(q, dev.task) >= 0)).sum())

    return {
        "scores": b.h.grade(dev, out, "adapter"),
        "mse": errors,
        "error": err,
        "actions": {
            key: int((selected[mode] != j).sum()) for key, j in selected.items()
        },
        "counts": [
            int(((mod != plain).any(1)).sum()),
            int((normal == y).sum()),
            int((changed == y).sum()),
            diff(bad[1], src[1]),
            diff(out[mode], out["zero"]),
            int((normal != changed).sum()),
            diff(drop[1], src[1]),
        ],
    }


def trial(seed, kind):
    rng = np.random.default_rng(seed)
    suite = kind(seed, rng)
    suite.train(rng)
    with torch.no_grad():
        general = suite.general(rng)
        return [dict(assess(suite, rng, a, v), general=general) for a, v in b.PATHS]


def study(seeds=SEEDS, kind=Centered):
    torch.set_num_threads(1)
    return b.h.report([trial(z, kind) for z in seeds], seeds, kind.main, N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

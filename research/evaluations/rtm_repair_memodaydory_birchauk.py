"""A sixteen-entry relation bank and four conditional branches per entry."""

import json

import numpy as np
import rtm_repair_memodaydory_stonechatfinch as data
import rtm_repair_memodaydory_wildredpoll as old
import torch

b, z, g, layer, task, live, law = (
    data.b,
    data.z,
    data.g,
    data.layer,
    data.task,
    data.live,
    data.law,
)
SEEDS = range(120501001, 120501005)
S = g.d.S[:16].astype(float)
PAIRS = (S[:, :, None] * S[:, None, :]).reshape(16, 16)
INDEX = b.e.FLIP.reshape(6, 16)[[0, 1, 3, 4]]


def setup(net):
    if np.any(net.prior.reshape(6, 16)[[2, 5]]):
        raise ValueError("unexpected third cause")
    rates = net.rate[INDEX[:, 0], :2]
    if not np.array_equal(
        net.rate[INDEX], np.broadcast_to(rates[:, None, np.arange(8) % 2], (4, 16, 8))
    ):
        raise ValueError("unmatched rates")
    return (
        net.prior[INDEX],
        rates,
        net.probe[INDEX].transpose(2, 0, 1),
        net.params[0],
        net.params[1],
    )


def likelihood(par, j, y, due):
    p = par[1].T[j % 2, :, None] * due
    v = y[:, None, None]
    return np.where(v == 0, 1 - p, p * (1 + v * par[2][j]) * 0.5)


def prepare(par, event):
    v = (1 + par[3] * S * event.hist[0][:, None, :]).prod(2)
    c = par[0] * np.stack((v, v[:, ::-1], v, v[:, ::-1]), 1)
    c *= likelihood(par, event.i, event.y, 1.0)
    mass = c.sum(1)
    if np.any(mass <= 0):
        raise ValueError("unsupported empty group")
    return mass, c / mass[:, None, :]


def norm(x):
    return x / x.sum(1, keepdims=True)


def contract(par, q, p, job, event):
    _, r, _, a, m = par
    natural = (q[:, 0] + q[:, 2]) - (q[:, 1] + q[:, 3])
    signs = np.choose(job, [1.0, 1.0, -1.0])

    def target(w):
        return np.where(job == 0, (natural * w) @ S, (w @ S) * signs) * a

    t = target(p)
    values = []
    for op in (0, 1):
        q0 = q[:, 0] * r[0, op] + q[:, 2] * r[2, op]
        q1 = q[:, 1] * r[1, op] + q[:, 3] * r[3, op]
        w = p * event.due[:, None]
        A = a * np.where(job == 0, ((q0 - q1) * w) @ S, ((q0 + q1) * w) @ S * signs)
        diff = q[:, op] * r[op, op] - q[:, op + 2] * r[op + 2, op]
        cross = (diff * w @ PAIRS).reshape(-1, 4, 4) * (a * m)
        values.append(
            abs(t - A).sum(1, keepdims=True)
            + np.maximum(abs(A[:, None]), abs(cross)).sum(2)
        )
    return 0.935 * (0.5 + np.stack(values, -1).reshape(len(p), 8) / 8)


class Channel:
    def __init__(self, par, view, w):
        mass, self.q = view
        self.par = par
        self.bank = norm(w * mass).reshape(-1, 4, 2, 2)
        self.done = False

    def read(self):
        return self.bank.reshape(-1, 16)

    def score(self, job, event):
        if self.done:
            raise ValueError("already used")
        return contract(self.par, self.q, self.read(), job, event)

    def update(self, rec):
        if self.done or np.any(rec.z == g.c.CANCEL):
            raise ValueError("requires one fresh outcome")
        h = self.q * likelihood(self.par, rec.j, rec.z, rec.due[:, None, None])
        mass = h.sum(1)
        if np.any(mass <= 0):
            raise ValueError("unsupported empty outcome")
        self.bank[:] = norm(self.read() * mass).reshape(self.bank.shape)
        self.done = True
        p = self.read()
        natural = 2 * (h[:, 0] + h[:, 2]) / mass - 1
        x = p @ S
        return (self.par[3] * np.stack(((p * natural) @ S, x, -x), -1)).reshape(-1, 12)


def check(pre, net, event, dev, w):
    view = prepare(pre, event)
    cell = Channel(pre, view, w)
    twin = Channel(pre, view, w)
    twin.bank[:] = np.roll(cell.read(), 1, axis=1).reshape(cell.bank.shape)
    ref1 = old.direct(old.posterior(net, event), w)
    base = old.score(net, ref1, dev, event)
    score = cell.score(dev.task, event)
    j = b.t.choose(event, score)
    alt = b.t.choose(event, twin.score(dev.task, event))
    rec = z.execute(dev, event, j)

    def delta(a, b):
        return float(np.max(abs(a - b)))

    errors = [delta(cell.read(), old.plane.marg(ref1)), delta(score, base)]
    answer = cell.update(rec)
    altanswer = twin.update(rec)
    ref2 = old.direct(old.posterior(net, rec), w)
    out = old.answer(net, ref2)
    errors.extend([delta(cell.read(), old.plane.marg(ref2)), delta(answer, out)])
    assert max(errors) < 1.0e-11, errors
    changed = np.max(abs(cell.read() - twin.read()), 1) > 1.0e-10

    def signs(x):
        return x.round(12) >= 0

    return (
        cell,
        errors,
        [
            len(j),
            int((j != b.t.choose(event, base)).sum()),
            int((signs(answer) != signs(out)).sum()),
            int((j != alt).sum()),
            int(changed.sum()),
            int((signs(answer) != signs(altanswer)).sum()),
            int((rec.z == 0).sum()),
            int((changed & (rec.z == 0)).sum()),
        ],
        rec,
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, _, _, net, rho, k, wires = system
    par = data.train(system, D, rng, rate)
    pre = setup(net)
    rows = []
    errs = []
    for u, v, t in data.paths(True):
        hist, notes = layer.history(rng, wires, u, rate)
        state = law.start(g.evidence(net, k, hist, notes), par)
        for mode in (u, v, t, u):
            dev, obs = layer.data.draw(rng, wires, mode, rate)
            event = data.pressure(g.start(rng, dev), rng)
            x, _ = g.l.extended(rng, obs, 8)
            p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), par)
            logits = (base.layer(base.layer(x, 0), 1)[:, -1] @ D).numpy()
            w = data.tables(net, rho, k, law.mix(p, h), obs, logits, par)[0][0]
            _, e, row, rec = check(pre, net, event, dev, w)
            state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
            errs.append(e)
            rows.append(row)
    return {
        "errors": np.max(errs, axis=0).tolist(),
        "counts": np.sum(rows, axis=0).tolist(),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

"""Change the terminal delta itself. Recompute the original state for continuation."""

import json

import numpy as np
import rtm_repair_memodaydory_birchauk as core
import rtm_repair_memodaydory_downypiper as proj
import torch
import torch.nn.functional as F

b, z, g, layer, data, live, law = (
    core.b,
    core.z,
    core.g,
    core.layer,
    core.data,
    core.live,
    core.law,
)
w, M, last = proj.w, proj.M, proj.last
SEEDS = range(120701001, 120701005)


def folded(s, args, u, i):
    q, k, v, decay, beta = args
    s = s * decay[:, i, :, None, None]
    for j in (0, 1):
        a = k[:, i, j]
        s = s + w.outer(a, beta[:, i, j, :, None] * (v[:, i, j] - w.project(s, a)))
    a = k[:, i, 2]
    dx = beta[:, i, 2, :, None] * (v[:, i, 2] - w.project(s, a))
    y = w.read(s, q) + dx * ((a * q).sum(2, keepdim=True) / np.sqrt(3))
    return y, u


class Prefix(proj.Prefix):
    def finish(self, x):
        P, Q, _ = self.maps
        n = len(x)
        base = self.base
        u = base.norm(x[:, -1]) * base.w[last.P + "norm.weight"]
        vk, a, beta = F.linear(u, P).split((42, 4, 12), -1)
        now0 = torch.cat((vk, F.linear(u, Q)), -1)
        v, k, q = F.silu(
            now0 * base.w[M + "conv1d.weight"][:, 0, -1] + self.history
        ).split((24, 18, 6), -1)
        q = w.unit(q.reshape(n, 2, 3)).repeat_interleave(2, dim=-2)
        k = w.unit(k.reshape(n, 1, 3, 2, 3)).repeat_interleave(2, dim=-2)
        decay = (
            -base.w[M + "A_log"].exp() * F.softplus(a + base.w[M + "dt_bias"])
        ).exp()
        args = (
            q,
            k,
            v.reshape(n, 1, 3, 4, 2),
            decay[:, None],
            beta.sigmoid().reshape(n, 1, 3, 4),
        )
        return folded(self.state, args, u, 0)

    def end(self, x, reuse=True, skip=True):
        out = (x[:, -1] @ self.head).sign()
        i = (
            torch.where(~last.certify(x, self.head, self.maps).all(1))[0]
            if skip
            else torch.arange(len(x))
        )
        self.c[6] += len(x) - len(i)
        y = x.new_empty((0, 4, 2))
        if len(i):
            t = x[i]
            if reuse and self.match(t):
                self.c[4:6] += len(i)
                y, u = self.finish(t)
            else:
                self.c[4:6] += [8 * len(i), 4 * len(i)]
                args, u = last.project(self.base, t, self.maps)
                s = last.advance(t.new_zeros((len(i), 4, 3, 2)), args, 0, 7)
                y, u = folded(s, args, u, 7)
            h = y.flatten(1) * F.silu(self.base.linear(M + "z_proj", u))
            h = (
                self.base.norm(h.reshape(len(i), 2, 4)).flatten(1)
                * self.base.w[M + "norm.weight"]
            )
            out[i] = (
                (t[:, -1] + self.base.linear(M + "out_proj", h)) @ self.head
            ).sign()
        return out, i.numpy(), y.numpy()


class State:
    def __init__(self, pre, view, tab, slot):
        mass, self.q = view
        self.pre = pre
        self.s = np.zeros((len(tab), 4, 3, 2))
        _, i, y = slot
        self.s[i, :, 0] = y
        self.write(core.norm(tab * mass))
        self.done = False

    def write(self, value):
        self.s[:, :, 1:] = value.reshape(-1, 4, 2, 2)

    def read(self):
        return self.s[:, :, 1:].reshape(-1, 16)

    def score(self, job, event):
        if self.done:
            raise ValueError("second action consumed")
        return core.contract(self.pre, self.q, self.read(), job, event)

    def update(self, rec):
        if self.done or np.any(rec.z == g.c.CANCEL):
            raise ValueError("missing or repeated observation")
        h = self.q * core.likelihood(self.pre, rec.j, rec.z, rec.due[:, None, None])
        mass = h.sum(1)
        if np.any(mass <= 0):
            raise ValueError("unsupported empty outcome")
        self.write(core.norm(self.read() * mass))
        p = self.read()
        self.s[:, :, 0, 0] = self.pre[3] * (
            (p * (2 * (h[:, 0] + h[:, 2]) / mass - 1)) @ core.S
        )
        self.s[:, :, 0, 1] = self.pre[3] * (p @ core.S)
        self.done = True

    def answer(self):
        if not self.done:
            raise ValueError("no response")
        x, y = self.s[:, :, 0, 0], self.s[:, :, 0, 1]
        return np.stack((x, y, -y), -1).reshape(-1, 12)


def draw(rng, wires, path, rate, shared):
    u, v, w0 = path
    past, notes = layer.history(rng, wires, u, rate)
    blocks = []
    for m in (u, v, w0, u):
        dev, obs = layer.data.draw(rng, wires, m, rate)
        event = data.pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        blocks.append((dev, obs, event, x, y))
    return past, notes, blocks


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    base, head, _, net, rho, k, wires = system
    par = data.train(system, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(10, int)
    errors = []
    for j, path in enumerate(data.paths(True)):
        hist, notes, blocks = draw(rng, wires, path, rate, j % 2 == 0)
        cache = Prefix(base, head)
        state = law.start(g.evidence(net, k, hist, notes), par)
        for dev, obs, event, x, _ in blocks:
            vec = base.layer(base.layer(x, 0), 1)
            signs, idx, y = slot = cache.end(vec)
            ref = (base.layer(vec, 2)[:, -1] @ head).sign()
            assert torch.equal(signs, ref)
            args, _ = last.project(base, vec, cache.maps)
            initial = vec.new_zeros((len(x), 4, 3, 2))
            clean = last.advance(initial, args)
            if len(idx):
                errors.append(float(abs(w.read(clean, args[0])[idx].numpy() - y).max()))
            p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), par)
            w0 = data.tables(
                net, rho, k, law.mix(p, h), obs, (vec[:, -1] @ D).numpy(), par
            )[0][0]
            view = core.prepare(pre, event)
            a = State(pre, view, w0, slot)
            alt = State(pre, view, w0, slot)
            alt.write(np.roll(a.read(), 1, axis=1))
            assert np.array_equal(a.s[:, :, 0], alt.s[:, :, 0])
            act = b.t.choose(event, a.score(dev.task, event))
            other = b.t.choose(event, alt.score(dev.task, event))
            rec = z.execute(dev, event, act)
            a.update(rec)
            alt.update(rec)
            out = a.answer()
            change = abs(a.s[:, :, 0] - alt.s[:, :, 0]).max((1, 2)) > 1.0e-10
            alt.s[:, :, 1:] = 0
            diff = (out.round(12) >= 0) != (alt.answer().round(12) >= 0)
            errors.append(float(abs(out - b.decode(net, rec, w0)).max()))
            restored = last.advance(initial, last.project(base, vec, cache.maps)[0])
            assert torch.equal(restored, clean)
            dirty = torch.from_numpy(a.s)
            future = layer.batch(system, rng, path[0], rate)[5]
            continuation = layer.old.follow(clean, future)
            leak = (
                abs(layer.old.follow(dirty, future) - continuation).amax((1, 2, 3))
                > 1.0e-10
            )
            assert torch.equal(layer.old.follow(restored, future), continuation)
            counts[:6] += [
                len(x),
                len(x) - len(idx),
                int((act != other).sum()),
                int(change.sum()),
                int(diff.sum()),
                int(leak.sum()),
            ]
            state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
        counts[6:] += cache.c[[0, 1, 4, 5]]
    assert max(errors) < 1.0e-10
    return {"counts": counts.tolist(), "error": max(errors)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

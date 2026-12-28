"""Cross validated prefix reuse with and without the initial sign certificate."""

import json

import numpy as np
import rtm_repair_memodaydory_kingskimmer as data
import rtm_repair_memodaydory_mistypipit as last
import torch
import torch.nn.functional as F

b, layer, g, live = data.b, data.layer, data.g, data.live
w, M = last.w, last.M
SEEDS = range(119301001, 119301005)


def evolve(u, vk, a, beta, base, s):
    n, t = u.shape[:2]
    v, k = F.silu(vk).split((24, 18), -1)
    k = w.unit(k.reshape(n, t, 3, 2, 3)).repeat_interleave(2, dim=-2)
    decay = (-base.w[M + "A_log"].exp() * F.softplus(a + base.w[M + "dt_bias"])).exp()
    args = None, k, v.reshape(n, t, 3, 4, 2), decay, beta.sigmoid().reshape(n, t, 3, 4)
    return last.advance(s, args, 0, t)


class Prefix:
    def __init__(self, base, head):
        self.base, self.head = base, head
        self.maps = last.compile_maps(base, head)
        self.key = None
        self.c = np.zeros(7, int)

    def match(self, x):
        first = x[:1, :7]
        if not torch.equal(first.expand(len(x), -1, -1), x[:, :7]):
            self.c[2] += 1
            return False
        if self.key is not None and torch.equal(first, self.key):
            self.c[1] += 1
            return True
        self.c[3] += int(self.key is not None)
        self.c[0] += 1
        self.key = first.clone()
        P, Q, _ = self.maps
        u = self.base.norm(first) * self.base.w[last.P + "norm.weight"]
        vk, a, beta = F.linear(u, P).split((42, 4, 12), -1)
        filt = self.base.w[M + "conv1d.weight"][:, 0]
        y = (F.pad(vk, (0, 0, 3, 0)).unfold(1, 4, 1) * filt[:42]).sum(-1)
        self.state = evolve(u, y, a, beta, self.base, x.new_zeros((1, 4, 3, 2)))
        h = torch.cat((vk[:, -3:], F.linear(u[:, -3:], Q)), -1)
        self.history = (h * filt[:, :3].T).sum(1)
        self.c[4:6] += [7, 3]
        return True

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
        s = last.advance(self.state, args, 0, 1)
        return s, q, u

    def project(self, x, reuse):
        if reuse and self.match(x):
            self.c[4:6] += len(x)
            return self.finish(x)
        self.c[4:6] += [8 * len(x), 4 * len(x)]
        args, u = last.project(self.base, x, self.maps)
        return last.advance(x.new_zeros((len(x), 4, 3, 2)), args), args[0], u

    def signs(self, x, reuse, skip):
        if not skip:
            s, q, u = self.project(x, reuse)
            return (last.out(self.base, x, u, s, q) @ self.head).sign()
        out = (x[:, -1] @ self.head).sign()
        idx = torch.where(~last.certify(x, self.head, self.maps).all(1))[0]
        self.c[6] += len(x) - len(idx)
        if len(idx):
            part = x[idx]
            s, q, u = self.project(part, reuse)
            out[idx] = (last.out(self.base, part, u, s, q) @ self.head).sign()
        return out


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
    system, _ = live.prepare(seed, rng)
    base, head = system[:2]
    caches = [Prefix(base, head) for _ in range(8)]
    for path in data.paths(True):
        _, _, blocks = draw(rng, system[-1], path, rate, False)
        prefix = blocks[0][3][:1, :7].clone()
        for shared in (False, True):
            for _, _, _, x, _ in blocks:
                y = x.clone()
                if shared:
                    y[:, :7] = prefix
                vec = base.layer(base.layer(y, 0), 1)
                ref = (base.layer(vec, 2)[:, -1] @ head).sign()
                for reuse in (False, True):
                    for skip in (False, True):
                        cache = caches[4 * shared + 2 * reuse + skip]
                        assert torch.equal(ref, cache.signs(vec, reuse, skip))
    return [r.c.tolist() for r in caches]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

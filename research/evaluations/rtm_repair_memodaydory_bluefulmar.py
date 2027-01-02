"""Within one frozen layer, compare all seven vectors before reusing a head prefix."""

import json

import numpy as np
import rtm_repair_memodaydory_snowydove as gate
import torch
import torch.nn.functional as F

task, last, w = gate.task, gate.last, gate.w
g = task.g
SEEDS = range(117901001, 117901005)


def step(u, vk, a, beta, rate, bias, s):
    n, t = u.shape[:2]
    v, k = F.silu(vk).split((12, 9), -1)
    k = w.unit(k.reshape(n, t, 3, 1, 3)).expand(-1, -1, -1, 2, -1)
    decay = (-rate * F.softplus(a + bias)).exp()
    args = None, k, v.reshape(n, t, 3, 2, 2), decay, beta.sigmoid().reshape(n, t, 3, 2)
    return last.advance(s, args, 0, t)


def build(base, prefix, blk):
    P, Q, kern, kq, rate, bias, _, _ = blk
    u = base.norm(prefix) * base.w[last.P + "norm.weight"]
    vk, a, b = F.linear(u, P).split((21, 2, 6), -1)
    y = (F.pad(vk, (0, 0, 3, 0)).unfold(1, 4, 1) * kern).sum(-1)
    s = step(u, y, a, b, rate, bias, u.new_zeros((1, 2, 3, 2)))
    history = (vk[:, -3:] * kern[:, :3].T).sum(1)
    q = (F.linear(u[:, -3:], Q) * kq[:, :3].T).sum(1)
    return s, history, q


def finish(base, x, block, cache):
    s, v0, q0 = cache
    P, Q, kern, kq, rate, bias, Z, W = block
    u = base.norm(x[:, -1:]) * base.w[last.P + "norm.weight"]
    vk, a, b = F.linear(u, P).split((21, 2, 6), -1)
    state = step(u, vk * kern[:, -1] + v0, a, b, rate, bias, s)
    q = w.unit(F.silu(F.linear(u[:, 0], Q) * kq[:, -1] + q0)[:, None]).expand(-1, 2, -1)
    out = w.read(state, q).flatten(1) * F.silu(F.linear(u[:, 0], Z))
    return base.norm(out) @ W, state


class Shared:
    def __init__(self, base, maps):
        self.base = base
        self.blocks = maps[1]
        self.prefix = None
        self.saved = {}
        self.stats = np.zeros(4, int)

    def match(self, x):
        first = x[:1, :7]
        if not torch.equal(x[:, :7], first.expand(len(x), -1, -1)):
            self.stats[3] += 1
            return False
        if self.prefix is None or not torch.equal(first, self.prefix):
            if self.prefix is not None:
                self.stats[2] += 1
            self.prefix = first.clone()
            self.saved.clear()
        return True

    def apply(self, x, j):
        if j not in self.saved:
            self.saved[j] = build(self.base, self.prefix, self.blocks[j])
            self.stats[0] += 1
        else:
            self.stats[1] += 1
        return finish(self.base, x, self.blocks[j], self.saved[j])

    def size(self):
        return self.prefix.untyped_storage().nbytes() + sum(
            t.untyped_storage().nbytes() for row in self.saved.values() for t in row
        )


def trunk(base, x):
    return base.layer(base.layer(x, 0), 1)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    base, head, _D, _net, _rho, _k, wires = gate.setup(seed, rng)
    maps = gate.layout(base, head)
    err = 0.0
    total = np.zeros(8, int)
    for u, v, w0 in task.paths(True):
        cache = Shared(base, maps)
        x, _ = g.l.extended(rng, task.layer.data.draw(rng, wires, u, rate)[1], 8)
        x[:, :7] = x[:1, :7].clone()
        variant = x.clone()
        variant[:, -1] = g.l.extended(
            rng, task.layer.data.draw(rng, wires, v, rate)[1], 8
        )[0][:, -1]
        changed = x.clone()
        changed[:, 0] *= -1
        outputs = []
        for idx, tokens in enumerate((x, variant, changed, x)):
            vec = trunk(base, tokens)
            ref = base.layer(vec, 2)[:, -1] @ head
            args, _ = g.a.layer_inputs(base, vec)
            truth = last.advance(vec.new_zeros((16, 4, 3, 2)), args)
            logits = vec[:, -1] @ head
            if idx == 2:
                bad = [
                    finish(base, vec, blk, cache.saved[j])
                    for j, blk in enumerate(cache.blocks)
                ]
                total[4] += int(
                    ((logits + sum(q[0] for q in bad)).sign() != ref.sign()).sum()
                )
                total[5] += int(
                    (
                        (torch.cat([q[1] for q in bad], 1) - truth)
                        .abs()
                        .amax((1, 2, 3))
                        > 1.0e-10
                    ).sum()
                )
            assert cache.match(vec)
            parts = [cache.apply(vec, j) for j in (0, 1)]
            live = torch.cat([q[1] for q in parts], 1)
            pred = logits + sum(q[0] for q in parts)
            assert torch.equal(pred.sign(), ref.sign())
            err = max(err, float(abs(live - truth).max()), float(abs(pred - ref).max()))
            outputs.append((pred, live))
            total[6] += len(vec)
            total[7] = max(total[7], cache.size())
        assert all(
            torch.equal(a, b) for a, b in zip(outputs[0], outputs[-1], strict=True)
        )
        mixed = vec.clone()
        mixed[7, 2, 0] += 1
        assert not cache.match(mixed)
        total[:4] += cache.stats
    assert err < 1.0e-10
    return {"counts": total.tolist(), "error": err}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, task.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

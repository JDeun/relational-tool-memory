"""Route two independent recurrent head groups directly from the preceding layer."""

import json

import numpy as np
import rtm_repair_memodaydory_mistypipit as last
import rtm_repair_memodaydory_palesiskin as task
import torch
import torch.nn.functional as F

g, b, z, layer, law = task.g, task.b, task.z, task.layer, task.law
w, M = last.w, last.M
SEEDS = range(117701001, 117701005)


def setup(seed, rng):
    base, head, D = b.i.fit(seed, rng)
    net, rho = g.train(rng)
    return base, head, D[1], net, rho, g.f.kernel(rho), g.links(rng)


def layout(base, head):
    packed, Q, _ = last.compile_maps(base, head)
    kernel = base.w[M + "conv1d.weight"][:, 0]
    W = base.w[M + "norm.weight"][:, None] * (base.w[M + "out_proj.weight"].T @ head)
    B = 2 * W.view(2, 4, 6).norm(dim=1)
    blocks = []
    for j in (0, 1):
        span = slice(2 * j, 2 * j + 2)
        v = torch.arange(24).reshape(3, 2, 4)[:, j].flatten()
        k = 24 + torch.arange(18).reshape(3, 2, 3)[:, j].flatten()
        u = 46 + torch.arange(12).reshape(3, 2, 2)[:, j].flatten()
        ix = torch.cat([v, k])
        sl = slice(4 * j, 4 * j + 4)
        blocks.append(
            (
                packed[torch.cat([ix, 42 + torch.arange(4)[span], u])],
                Q[3 * j : 3 * j + 3],
                kernel[ix],
                kernel[42 + 3 * j : 45 + 3 * j],
                base.w[M + "A_log"][span].exp(),
                base.w[M + "dt_bias"][span],
                base.w[M + "z_proj.weight"][sl],
                W[sl],
            )
        )
    return B, blocks


def group(base, x, block):
    P, Q, kern, kq, rate, bias, Z, W = block
    u = base.norm(x) * base.w[last.P + "norm.weight"]
    n = len(x)
    vk, a, beta = F.linear(u, P).split((21, 2, 6), -1)
    q = F.silu((F.linear(u[:, -4:], Q) * kq.T).sum(1))
    q = w.unit(q[:, None]).expand(-1, 2, -1)
    y = F.pad(vk, (0, 0, 3, 0))
    v, k = F.silu((y.unfold(1, 4, 1) * kern).sum(-1)).split((12, 9), -1)
    k = w.unit(k.reshape(n, 8, 3, 1, 3)).expand(-1, -1, -1, 2, -1)
    decay = (-rate * F.softplus(a + bias)).exp()
    args = q, k, v.reshape(n, 8, 3, 2, 2), decay, beta.sigmoid().reshape(n, 8, 3, 2)
    s = last.advance(x.new_zeros((n, 2, 3, 2)), args)
    out = w.read(s, q).flatten(1) * F.silu(F.linear(u[:, -1], Z))
    return base.norm(out) @ W


def clear(logits, bound):
    return (logits.abs() > bound + 1.0e-10).all(1)


def costs(base, x, logits, maps):
    B, blocks = maps
    delta = [group(base, x, blk) for blk in blocks]
    done = clear(logits, B.sum(0))
    save = torch.stack([clear(logits + delta[j], B[1 - j]) for j in range(2)], 1)
    return 2 - done[:, None].long() - save.long(), logits + sum(delta)


def route(base, x, logits, maps, order):
    B, blocks = maps
    out = logits.clone()
    active = ~clear(out, B.sum(0))
    count = 0
    for stage in range(2):
        for j in range(2):
            idx = torch.where(active & (order == (j ^ stage)))[0]
            if len(idx):
                out[idx] += group(base, x[idx], blocks[j])
                count += len(idx)
                if stage == 0:
                    active[idx] = ~clear(out[idx], B[1 - j])
    return out.sign(), count


def plain(x, logits, B):
    return torch.cat(
        [x[:, -1], logits.abs() / (B.sum(0) + 1.0e-8), torch.ones_like(logits[:, :1])],
        1,
    )


def full(feat, table):
    return torch.cat([feat, 16 * b.vec(table) - 1], 1)


def train(base, head, D, net, k, par, data, rng, maps):
    plain_x = []
    all_x = []
    target = []
    for old, like, batches in data:
        p, h, _, _ = law.advance(law.start(old, par), like, par)
        obs = np.vstack([r[1] for r in batches])
        x, _ = g.l.extended(rng, obs, 8)
        x = base.layer(base.layer(x, 0), 1)
        cue = (x[:, -1] @ D).sign().numpy()
        table = task.table(net, k, law.mix(p, h), cue, par)
        logits = x[:, -1] @ head
        c, _ = costs(base, x, logits, maps)
        plain_x.append(plain(x, logits, maps[0]))
        all_x.append(full(plain_x[-1], table))
        target.append((c[:, 0] - c[:, 1]).to(x.dtype))
    y = torch.cat(target)

    def solve(v):
        z = torch.cat(v)
        return torch.linalg.solve(
            z.T @ z + 0.1 * torch.eye(z.shape[1], dtype=z.dtype), z.T @ y
        )

    return solve(plain_x), solve(all_x)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    base, head, D, net, rho, k, wires = setup(seed, rng)
    maps = layout(base, head)
    data = task.switch(net, k, wires, rng, rate, True)
    par = law.fit(data, False)
    small, big = train(base, head, D, net, k, par, data, rng, maps)
    rows = []
    err = 0.0
    for u, v, w0 in task.paths(True):
        past, notes = layer.history(rng, wires, u, rate)
        state = law.start(g.evidence(net, k, past, notes), par)
        total = np.zeros(11, int)
        for mode in (u, v, w0, u):
            dev, obs, event, x, _, _, y = layer.batch(
                (base, head, D, net, rho, k, wires), rng, mode, rate
            )
            event = task.pressure(event, rng)
            cue = (x[:, -1] @ D).sign().numpy()
            p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), par)
            tab = task.table(net, k, law.mix(p, h), cue, par)
            logits = x[:, -1] @ head
            feat = plain(x, logits, maps[0])
            order = (full(feat, tab) @ big > 0).long()
            signs, count = route(base, x, logits, maps, order)
            c, check = costs(base, x, logits, maps)
            truth = y[:, -1] @ head
            err = max(err, float(abs(check - truth).max()))
            assert torch.equal(signs, truth.sign())

            def use(o, c=c):
                return int(c[torch.arange(len(o)), o.long()].sum())

            assert count == use(order)
            gap = maps[0][:, None] - abs(logits)
            first = gap.amax(2).argmax(0)
            swap = full(feat, np.roll(tab, 1, axis=0)) @ big > 0
            total += [
                32,
                int(c[:, 0].sum()),
                int(c[:, 1].sum()),
                use(first),
                use(feat @ small > 0),
                count,
                use(swap),
                int(c.min(1).values.sum()),
                int((swap != order).sum()),
                int((cue != obs).sum()),
                int((c[:, 0] != c[:, 1]).sum()),
            ]
            rec = z.execute(dev, event, event.j)
            state = law.advance(state, g.evidence(net, k, rec, obs), par)[2]
        rows.append(total.tolist())
    assert err < 1.0e-10
    return {"rows": rows, "error": err}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, task.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

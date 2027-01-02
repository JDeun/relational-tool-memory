"""One edited state, tracked by a key vector and an innovation vector."""

import json

import numpy as np
import rtm_repair_memodaydory_maplegate as z
import torch

b, w = z.b, z.w
SEEDS = range(96501001, 96501005)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def along(u, q):
    norm = dot(q, q)
    return q * dot(q, u) / torch.where(norm > 0, norm, 1.0)


def adjust(e, a, c, beta, lam):
    if not lam:
        return 0.0
    norm = (dot(e, e) * dot(a, a)).sqrt()
    cosine = dot(e, a) / torch.where(norm > 0, norm, 1.0)
    return lam * beta * (1 - beta) * torch.tanh(c) * cosine


def run(inputs, r, lam, mode="internal", store=None, trace=False):
    q, k, v, g, beta = inputs
    assert mode in ("internal", "external")
    internal = mode == "internal"
    s = q.new_zeros((len(q), 4, 3, 2))
    a = u = None
    reads = []
    logs = []
    for t in range(q.shape[1]):
        decay = g[:, t, :, None]
        s = s * decay[..., None]
        if t > 2:
            u = u * decay
        for j in range(3):
            key = k[:, t, j]
            strength = beta[:, t, j, :, None]
            e = v[:, t, j] - w.project(s, key)
            step = strength * e
            if t == j == 2:
                a = w.EPS * strength * (1 - strength) * e
                u = key * r[..., None]
                if internal:
                    step = step + a * r[..., None]
            elif t > 2:
                c = dot(key, u)
                residual = e if internal else e - c * a
                extra = adjust(residual, a, c, strength, lam)
                if trace:
                    logs.append(residual)
                u = u + key * (extra - strength * c)
                if internal and lam:
                    step = step + extra * a
            s = s + w.outer(key, step)
        query = q[:, t]
        if t >= 2:
            par = along(u, query)
            if internal:
                s = s - w.outer(par, a)
            u = u - par
            if store is not None:
                s, u, a = store(s, u, a)
        reads.append(w.read(s, query))
    return torch.stack(reads, 1), s, u, a, logs


def prepare(q, k, v, g, beta):
    return (
        w.unit(q).repeat_interleave(2, dim=-2),
        w.unit(k).repeat_interleave(2, dim=-2),
        v,
        g.exp(),
        beta,
    )


def layer(base, x, r, lam, mode="internal", store=None, trace=False):
    data = []

    def core(*args):
        out = run(prepare(*args), r, lam, mode, store, trace)
        data.append(out[1:])
        return out[0]

    return w.Dory(base.c, base.w, core).layer(x, 2), data[0]


def extended(rng, obs, length):
    x, y = b.i.inputs(rng, obs)
    if length > 4:
        pre = b.vec(rng.uniform(-1, 1, (len(x), length - 4, 8)))
        x = torch.cat([x[:, :3], pre, x[:, 3:]], 1)
    return x, y


def trial(seed):
    rng = np.random.default_rng(seed)
    base, head, _ = b.i.fit(seed, rng)
    rows = []
    for length in (4, 8, 16, 32):
        obs = b.c.drawsign(rng, (128, 4))
        x, y = extended(rng, obs, length)
        x = base.layer(base.layer(x, 0), 1)
        orig = base.layer(x, 2) @ head
        r = b.vec(rng.uniform(-1, 1, (len(x), 4)))
        for lam in (0, 1):
            modified, (s, u, a, log) = layer(base, x, r, lam, trace=True)
            ref, (s0, u0, a0, compare) = layer(base, x, r, lam, "external", trace=True)
            logits = modified @ head
            err = [
                float(d.abs().max())
                for d in (
                    logits - orig,
                    ref @ head - orig,
                    u - u0,
                    a - a0,
                    s - s0 - w.outer(u, a),
                    torch.stack(log) - torch.stack(compare),
                )
            ]
            assert max(err) < 1e-10
            size = u.norm(dim=-1) * a.norm(dim=-1)
            changed = [
                int(((log[h] - e).abs().amax((1, 2)) > 1e-12).sum())
                for h, e in enumerate(layer(base, x, 0 * r, 0, trace=True)[1][-1])
            ]
            if not lam:
                linear = u.clone()
            rows.append(
                {
                    "length": length,
                    "lam": lam,
                    "error": err,
                    "flips": int((logits.sign() != orig.sign()).sum()),
                    "same": int((logits[:, -1].sign() == y).sum()),
                    "small": [int((size < v).sum()) for v in (1e-6, 1e-12)],
                    "median": float(size.median()),
                    "changed": changed,
                    "moved": int(((u - linear).abs().amax(-1) > 1e-12).sum()),
                }
            )
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

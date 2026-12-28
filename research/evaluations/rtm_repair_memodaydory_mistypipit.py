"""Issue only the Q rows needed for a terminal read, retaining every state write."""

import json

import numpy as np
import rtm_repair_memodaydory_glassfinch as law
import rtm_repair_memodaydory_paleauk as layer
import torch
import torch.nn.functional as F

g, w, key, b = layer.g, layer.w, layer.key, layer.b
SEEDS = range(116301001, 116301005)
P = "model.layers.2."
M = P + "mixer."


def compile_maps(base, head):
    def stack(names):
        return torch.cat([base.w[M + n + "_proj.weight"] for n in names])

    out = stack(["out"])
    gamma = base.w[M + "norm.weight"]
    bound = 2 * torch.linalg.vector_norm(
        (gamma[:, None] * (out.T @ head)).reshape(2, 4, 6), dim=1
    ).sum(0)
    return stack(["v", "k", "a", "b"]), stack(["q"]), bound


def project(base, x, maps):
    packed, Q, _ = maps
    n, t, _ = x.shape
    u = base.norm(x) * base.w[P + "norm.weight"]
    kernel = base.w[M + "conv1d.weight"][:, 0]
    width = kernel.shape[-1]
    vk, a, beta = F.linear(u, packed).split((42, 4, 12), -1)
    q = F.linear(u[:, -width:], Q)
    q = F.silu((q * kernel[42:].T).sum(1))
    y = F.pad(vk, (0, 0, width - 1, 0))
    v, k = F.silu((y.unfold(1, width, 1) * kernel[:42]).sum(-1)).split((24, 18), -1)
    rate = base.w[M + "A_log"].exp()
    decay = (-rate * F.softplus(a + base.w[M + "dt_bias"])).exp()
    q = w.unit(q.reshape(n, 2, 3)).repeat_interleave(2, dim=-2)
    k = w.unit(k.reshape(n, t, 3, 2, 3)).repeat_interleave(2, dim=-2)
    return (
        q,
        k,
        v.reshape(n, t, 3, 4, 2),
        decay,
        beta.sigmoid().reshape(n, t, 3, 4),
    ), u[:, -1]


def out(base, x, u, s, q):
    y = w.read(s, q).flatten(1) * F.silu(base.linear(M + "z_proj", u))
    y = base.norm(y.reshape(len(y), 2, 4)).flatten(1) * base.w[M + "norm.weight"]
    return x[:, -1] + base.linear(M + "out_proj", y)


def advance(s, args, start=0, stop=8):
    _q, k, v, decay, beta = args
    for i in range(start, stop):
        s = s * decay[:, i, :, None, None]
        for j in range(3):
            a = k[:, i, j]
            val = v[:, i, j] - w.project(s, a)
            s = s + w.outer(a, beta[:, i, j, :, None] * val)
    return s


def terminal(base, x, maps):
    args, u = project(base, x, maps)
    s = advance(x.new_zeros((len(x), 4, 3, 2)), args)
    return out(base, x, u, s, args[0]), s


def certify(x, head, maps):
    return abs(x[:, -1] @ head) > maps[2] + 1.0e-10


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    base, head, *_ = system
    maps = compile_maps(base, head)
    counts = np.zeros(7, dtype=int)
    errors = []
    for rev in (False, True):
        for path in law.paths(rev):
            for mode in (*path, path[0]):
                _dev, _obs, _event, x, _cue, ref, y = layer.batch(
                    system, rng, mode, rate
                )
                args, u = project(base, x, maps)
                s0 = x.new_zeros((16, 4, 3, 2))
                real = advance(s0, ref)
                pred, s = terminal(base, x, maps)
                truncated = advance(s0, args, 4)
                future = layer.batch(system, rng, mode, rate)[5]
                clean = layer.old.follow(real, future)
                logits = y[:, -1] @ head
                safe = certify(x, head, maps)
                changed = (x[:, -1] @ head).sign() != logits.sign()
                assert not (safe & changed).any()
                assert torch.equal((pred @ head).sign(), logits.sign())
                errors.extend(
                    [
                        float(abs(pred @ head - logits).max()),
                        float(abs(s - real).max()),
                        float(abs(layer.old.follow(s, future) - clean).max()),
                        float(abs(args[0] - ref[0][:, -1]).max()),
                    ]
                )
                missed = (
                    out(base, x, u, truncated, args[0]) @ head
                ).sign() != logits.sign()
                leak = (layer.old.follow(truncated, future) - clean).abs().amax(
                    (1, 2, 3)
                ) > 1.0e-10
                counts += [
                    int(safe.sum()),
                    int(safe.all(1).sum()),
                    int(safe.all()),
                    int(changed.sum()),
                    int(changed.any(1).sum()),
                    int(missed.sum()),
                    int(leak.sum()),
                ]
    assert max(errors) < 1.0e-10
    return {"counts": counts.tolist(), "error": max(errors)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, law.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

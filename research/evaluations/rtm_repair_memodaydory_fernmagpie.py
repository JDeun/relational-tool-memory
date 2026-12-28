"""Two channels in the recurrent matrix, with a clean projection as reference."""

import json
import math

import rtm_repair_memodaydory_silverpetronia as t
import torch

w, m, l = t.late.w, t.late.m, t.l
SEEDS = range(100101001, 100101007)


def prefix(args):
    q, k, v, g, beta = args
    if q.shape[1] != 8:
        raise ValueError("expected eight tokens")
    s = q.new_zeros((len(q), 4, 3, 2))
    reads = []
    for i in range(7):
        s = s * g[:, i, :, None, None]
        for j in range(3):
            key = k[:, i, j]
            e = v[:, i, j] - w.project(s, key)
            s = s + w.outer(key, beta[:, i, j, :, None] * e)
        reads.append(w.read(s, q[:, i]))
    return s * g[:, 7, :, None, None], m.normal(q[:, 6]), reads


def inject(s, n, x):
    return s + w.outer(n, x), w.project(s, n)


def tail(args, s, n, ref, lam, direct=False, trace=False):
    q, k, v, _, beta = args
    errors = []
    for j in range(3):
        x = ref if direct else w.project(s, n) - ref
        key = k[:, 7, j]
        strength = beta[:, 7, j, :, None]
        c = l.dot(key, n)
        residual = v[:, 7, j] - w.project(s, key)
        if direct:
            base = residual
            changed = residual - c * x
        else:
            changed = residual
            base = residual + c * x
        if trace:
            errors.append(changed)
        extra = (
            lam * strength * (1 - strength) * torch.tanh(c) * torch.tanh(changed) * x
        )
        step = strength * base
        s = s + w.outer(key, step)
        if direct:
            ref = x + extra
        else:
            s = s + w.outer(n, extra)
            ref = ref + c * step
    x = ref if direct else w.project(s, n) - ref
    query = q[:, 7]
    last = w.read(s, query)
    if not direct:
        last = last - l.dot(query, n) * x / math.sqrt(query.shape[-1])
    # An all-zero key history implies an exactly zero ordinary state per head.
    active = (k != 0).any(dim=(1, 2, 4))
    last = torch.where(active[..., None], last, 0.0)
    return last, x, s, errors


def circuit(args, x, lam, direct=False, trace=False):
    s, n, reads = prefix(args)
    matrix, ref = (s, x) if direct else inject(s, n, x)
    last, out, state, res = tail(args, matrix, n, ref, lam, direct, trace)
    return torch.stack([*reads, last], 1), out, state, res


def draw(seed):
    rng = torch.Generator().manual_seed(seed)

    def z(*shape):
        return torch.randn(64, 8, *shape, generator=rng, dtype=torch.float64)

    q, k = z(4, 3), z(3, 4, 3)
    q[0] = 0
    k[1] = 0
    q, k = (
        torch.nn.functional.normalize(q, dim=-1),
        torch.nn.functional.normalize(k, dim=-1),
    )
    return (q, k, z(3, 4, 2), z(4).sigmoid(), z(3, 4).sigmoid()), z(4, 2)[:, 0].tanh()


def trial(seed):
    args, x = draw(seed)
    s, n, _ = prefix(args)
    matrix, ref = inject(s, n, x)

    def error(a, b):
        return float((a - b).abs().max())

    scores = []
    for lam in (-1.0, 0.0, 1.0):
        y, out, state, res = tail(args, matrix, n, ref, lam, trace=True)
        base, u, clean, log = tail(args, s, n, x, lam, True, True)
        metrics = [
            error(y, base),
            error(u, out),
            error(state, clean + w.outer(n, out)),
            error(torch.stack(res), torch.stack(log)),
        ]
        if not lam:
            metrics.append(error(out, x))
        assert max(metrics) < 1.0e-10 and torch.equal(y.sign(), base.sign())
        scores.append(metrics)

    def probe(z):
        return tail(args, matrix, n, ref, z)[1].square().mean()

    a = torch.tensor(0.37, dtype=x.dtype, requires_grad=True)
    grad = torch.autograd.grad(probe(a), a)[0]
    check = (probe(0.37001) - probe(0.36999)) / 2.0e-5
    delta = error(grad, check)
    assert delta < 1.0e-7
    y, u, _, res = tail(args, matrix, n, ref, 1.0, trace=True)
    changes = []
    for new in (s, inject(s, n, x.flip(-1))[0]):
        other, out, _, z = tail(args, new, n, ref, 1.0, trace=True)
        assert error(y, other) < 1.0e-10
        changes.append(
            [
                int(((i - j).abs().amax((-1, -2)) > 1e-10).sum())
                for i, j in zip([*res, u], [*z, out], strict=True)
            ]
        )
    assert changes == [[63, 63, 63, 64]] * 2
    return {"errors": scores, "gradient": delta, "changes": changes}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

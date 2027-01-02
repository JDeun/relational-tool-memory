"""LARCH. Latest-layer interventions in the oldest value or query tap."""

import json
from collections import Counter

import rtm_repair_memodaydory_ash as ash
import torch
from torch.nn import functional as F

t, g, DT = ash.t, ash.g, ash.DT
SEEDS = (1743101, 1743102, 1743103)
TOKENS = (4, 6, 9)
TOL = 1e-10


def direct_projection(net, prev, x, write, channel):
    """Apply the six offsets to preactivations without editing the window."""
    u, p, decay, beta = g.cache._project(net, x)
    window = torch.cat((prev.tail, p[:, None]), 1)
    taps = net.w[g.cache._MIX + "conv1d.weight"][:, 0]
    raw = (window.transpose(1, 2) * taps).sum(-1)
    start = 0 if channel == "v" else 42
    diff = write * taps[start : start + 6, 0]
    v, k, q = F.silu(raw + F.pad(diff, (start, 42 - start))).split((24, 18, 6), -1)
    key = g.s.unit(k.reshape(-1, 3, 2, 3)).repeat_interleave(2, dim=2)
    state = g.s.advance(prev.state, decay, beta, key, v.reshape(-1, 3, 4, 2))
    return g.cache.Cache(window[:, 1:].clone(), state), u, q.reshape(-1, 2, 3)


def step(stack, caches, tokens, write, channel, direct=False):
    """Read one token. The oldest tap expires after this step, its state change need not."""
    if channel not in ("v", "q") or write.shape != (len(tokens), 6):
        raise ValueError("expected six values or queries per token")
    x = stack.ctx.net.w["model.embed_tokens.weight"][tokens]
    updated = []
    counts = Counter()
    for h, net, prev in zip(t.SITES, stack.nets, caches, strict=True):
        if h == 4 and direct:
            saved, u, q = direct_projection(net, prev, x, write, channel)
        else:
            if h == 4:
                start = 0 if channel == "v" else 42
                patch = F.pad(write[:, None], (start, 42 - start, 0, 2))
                prev = prev._replace(tail=prev.tail + patch)
            saved, u, q = g.project(net, prev, x, counts)
        x = g.emit(net, h, x, u, q, saved.state, counts)
        updated.append(saved)
    return x, tuple(updated)


def sequence(stack, writes, channel, direct=False):
    n = writes.shape[1]
    state = ash.initial(stack, n)
    outputs = []
    for token, w in zip(TOKENS, writes, strict=True):
        h, state = step(stack, state, torch.full((n,), token), w, channel, direct)
        outputs.append(h)
    packed = torch.cat([v.flatten(1) for cache in state for v in cache], 1)
    return torch.stack(outputs, dim=1), packed


def differentiated(stack, writes, channel, direct, probe):
    # Independent graphs for the physical and direct computations. Each row
    # uses its own fixed random direction for the three output tokens.
    z = writes.detach().clone().requires_grad_()
    out, state = sequence(stack, z, channel, direct)
    vjp = torch.autograd.grad(out, z, grad_outputs=probe)[0][0]
    return out.detach(), state.detach(), vjp


def differences(a, b):
    err = (a - b).abs().amax(-1)
    if not torch.isfinite(err).all():
        raise ArithmeticError("non-finite difference")
    return {"max": float(err.max()), "changed": int((err > TOL).sum())}


def audit(seed):
    n = 64
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed * 100 + 17)
    writes = torch.randn(3, n, 6, dtype=DT, generator=rng)
    probe = torch.randn(n, 3, 8, dtype=DT, generator=rng)
    clean, empty = sequence(stack, torch.zeros_like(writes), "q")
    cases = []
    for channel in ("q", "v"):
        for schedule in ("first", "every"):
            z = writes.clone()
            if schedule == "first":
                z[1:] = 0
            actual, state, vjp = differentiated(stack, z, channel, False, probe)
            direct, saved, grad = differentiated(stack, z, channel, True, probe)
            outs = [differences(actual[:, i], direct[:, i]) for i in range(3)]
            final = differences(state, saved)
            first = differences(vjp, grad)
            if max(d["max"] for d in [*outs, final]) > TOL or first["max"] > 1e-8:
                raise ArithmeticError("direct expansion mismatch")
            cases.append(
                {
                    "channel": channel,
                    "schedule": schedule,
                    "outputs": outs,
                    "state": final,
                    "first_vjp": first,
                    "vs_clean": [
                        differences(actual[:, i], clean[:, i]) for i in range(3)
                    ],
                    "state_vs_clean": differences(state, empty),
                }
            )
    return {"seed": seed, "rows": n, "tokens": TOKENS, "cases": cases}


if __name__ == "__main__":
    t.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))

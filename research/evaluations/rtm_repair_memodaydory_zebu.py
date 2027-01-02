"""ZEBU. Repair a single changed layer-four input, then transport its effect."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_gaur as a
import torch

g = a.g
TOL = 1e-10
TAPS = 4


def innovations(frame):
    beta = frame.b.reshape(*frame.k.shape[:-1])
    if not bool(
        ((beta >= 0) & (beta <= 1)).all()
        and (frame.k.norm(dim=-1) <= 1 + 1e-14).all()
        and (frame.d <= 0).all()
    ):
        raise ArithmeticError("not a contraction")
    return list(zip(frame.k.unbind(1), beta.unbind(1), strict=True))


def transport(delta, frame):
    z = delta * frame.d.exp()[..., None, None]
    for k, b in innovations(frame):
        proj = (k[..., None] * z).sum(-2)
        z = z - k[..., None] * (b[..., None] * proj).unsqueeze(-2)
    return z


def adjoint(q, frames):
    for frame in reversed(frames):
        for k, b in reversed(innovations(frame)):
            q = q - k * (b * (k * q).sum(-1))[..., None]
        q = q * frame.d.exp()[..., None]
    return q


def envelope(delta, frames):
    bound = delta.norm(dim=(-1, -2))
    for frame in frames:
        bound = bound * frame.d.exp()
    return bound


def repair(stack, baseline, edited_x):
    """Return states and reads. Only the first layer-four input may change."""
    net = stack.nets[-1]
    prior = a.t.expand(stack.prev[-1], len(edited_x))
    if prior.tail.shape[1] != TAPS - 1 or not baseline:
        raise ValueError("expected four convolution taps and a nonempty trace")
    out = []
    for j, item in enumerate(baseline):
        if j < TAPS:
            new = a.step(net, prior, item.x if j else edited_x)
            prior = new.cache
            if j + 1 == TAPS:
                delta = new.cache.state - item.cache.state
        else:
            delta = transport(delta, item)
            state = item.cache.state + delta
            y = g.emit(net, 4, item.x, item.u, item.q, state, Counter())
            new = item._replace(cache=item.cache._replace(state=state), hidden=y)
        out.append(new)
    return out


def reverse_only(net, last, delta, frames):
    q = g.s.unit(last.q).repeat_interleave(2, 1) / math.sqrt(last.q.shape[-1])
    p = adjoint(q, frames)
    raw = (last.cache.state * q[..., None]).sum(-2) + (delta * p[..., None]).sum(-2)
    gate = torch.nn.functional.silu(net.linear(g.cache._MIX + "z_proj", last.u))
    return g.post(net, 4, last.x, gate, raw, Counter())


def error(x, y):
    e = float((x - y).abs().max())
    if not math.isfinite(e):
        raise ArithmeticError("nonfinite error")
    return e


@torch.no_grad()
def audit(seed):
    stack = a.t.make(seed)
    ids = a.tokens(seed)
    old = a.drive(stack, ids)
    new = a.drive(stack, ids, edit=True)
    recovered = repair(stack, old, new[0].x)
    start = TAPS - 1
    delta = new[start].cache.state - old[start].cache.state
    report = {}
    for j, (base, full, trial) in enumerate(zip(old, new, recovered, strict=True)):
        actual = full.cache.state - base.cache.state
        checks = {
            k: error(getattr(full, k), getattr(trial, k))
            for k in ("q", "k", "v", "u", "x", "b", "d", "hidden")
        }
        checks.update(
            state=error(full.cache.state, trial.cache.state),
            tail=error(full.cache.tail, trial.cache.tail),
        )
        if j >= start:
            checks["tail_rejoined"] = error(full.cache.tail, base.cache.tail)
        if j > start:
            suffix = old[TAPS : j + 1]
            checks["reverse"] = error(
                reverse_only(stack.nets[-1], base, delta, suffix), full.hidden
            )
            gap = actual.norm(dim=(-1, -2)) - envelope(delta, suffix)
            checks["excess"] = error(gap.clamp(min=0), torch.zeros_like(gap))
        if max(checks.values()) > TOL:
            raise ArithmeticError((j, checks))
        report[str(j)] = {
            "checks": checks,
            "delta": float(actual.norm(dim=(-1, -2)).max()),
            "x_effect": error(full.x, base.x),
            "tail_effect": error(full.cache.tail, base.cache.tail),
            "q_effect": error(full.q, base.q),
            "key_effect": error(full.k, base.k),
            "state_effect": error(full.cache.state, base.cache.state),
            "hidden_effect": error(full.hidden, base.hidden),
        }
    return report


if __name__ == "__main__":
    a.t.setup()
    print(
        json.dumps(
            {"tol": TOL, "taps": TAPS, "nets": {str(s): audit(s) for s in a.SEEDS}},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

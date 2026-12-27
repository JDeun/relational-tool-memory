"""GRASSBIRD. Independent feedback paths, using either a state or innovations."""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_shama import rows
from rtm_repair_memodaydory_wake import fixture
from torch.nn import functional as F

D = torch.float64
TOL = 1e-9
P = "model.layers.0.mixer."
FULL = (0, 1)
ROUTES = (((0,), 1), ((1,), 1), ((0,), 3), ((1,), 3), (FULL, 3))


class Trace(NamedTuple):
    first: torch.Tensor
    route: torch.Tensor
    written: torch.Tensor
    last: torch.Tensor


def mat_step(q, k, v, beta, decay, prior):
    """One real token. Two value heads per key head."""
    b, heads, _ = q.shape
    state = (
        q.new_zeros(b, heads * 2, 3, 2)
        if prior is None
        else prior * decay[..., None, None]
    )
    for j in range(k.size(1)):
        key = k[:, j].repeat_interleave(2, 1)[..., None]
        pred = (key * state).sum(-2)
        delta = (v[:, j] - pred) * beta[:, j, :, None]
        state = state + key * delta.unsqueeze(-2)
    return (state * q.repeat_interleave(2, 1)[..., None]).sum(-2) / math.sqrt(3), state


def expansion(q, k, v, beta, decay, prior):
    """Independent predictor. Never build a key-width by value-width state."""
    terms = [] if prior is None else [(a, d * decay[..., None]) for a, d in prior]

    def at(x):
        y = x.new_zeros(len(x), x.size(1) * 2, 2)
        for key, d in terms:
            y = y + (x * key).sum(-1).repeat_interleave(2, 1)[..., None] * d
        return y

    for j in range(k.size(1)):
        key = k[:, j]
        terms.append((key, beta[:, j, :, None] * (v[:, j] - at(key))))
    return at(q) / math.sqrt(3), terms


def step(net, x, backend, route, previous=None):
    groups, m = ROUTES[route]
    ix = rows(groups, m)
    n, g = len(x), len(groups)
    w = net.w
    u = net.norm(x) * w["model.layers.0.norm.weight"]

    def linear(tag):
        return F.linear(u, w[P + tag + "_proj.weight"][ix[tag]])

    cols = ix["v"] + [24 + j for j in ix["k"]] + [42 + j for j in ix["q"]]
    kernel = w[P + "conv1d.weight"][cols, 0]
    packed = torch.cat([linear(tag) for tag in "vkq"], -1)
    raw = packed * kernel[:, -1]
    past = None
    if previous is not None:
        cached, past = previous
        raw = raw + cached[:, cols] * kernel[:, -2]
    v, k, q = F.silu(raw).split([len(ix[tag]) for tag in "vkq"], -1)
    beta = linear("b").sigmoid().view(n, m, 2 * g)
    decay = (
        -w[P + "A_log"][ix["a"]].exp()
        * F.softplus(linear("a") + w[P + "dt_bias"][ix["a"]])
    ).exp()
    out, carry = backend(
        unit(q.view(n, g, 3)),
        unit(k.view(n, m, g, 3)),
        v.view(n, m, g * 2, 2),
        beta,
        decay,
        past,
    )
    gated = out.flatten(1) * F.silu(linear("z"))
    mixed = net.norm(gated.view(n, g, 4)).flatten(1) * w[P + "norm.weight"][ix["z"]]
    return x + F.linear(mixed, w[P + "out_proj.weight"][:, ix["z"]]), (packed, carry)


def restrict(previous, which, groups):
    raw, h = previous
    heads = [2 * g + j for g in groups for j in range(2)]
    if isinstance(h, list):
        part = [(key[which][:, list(groups)], d[which][:, heads]) for key, d in h]
    else:
        part = h[which][:, heads]
    return raw[which], part


def dot(x, d):
    return (x * d).sum(-1)


def combine(p, b, r, context):
    z = (1.25 * b).tanh()
    return ((1 - r) * torch.where(context, p * z, p) + (1 + r) * z) / 2


def run(
    net, x, d, r, context, backend=mat_step, *, route=None, write=True, blind=False
):
    first, previous = step(net, x[:, 0], backend, 4)
    p = (1.25 * dot(x[:, 0] if blind else first, d)).tanh()
    if route is None:
        group = (dot(x[:, 0] if blind else first - x[:, 0], d) > 0).long()
        route = group + 2 * ((p * r).abs() < 0.25).long()
    b = dot(x[:, 1], d)
    written = x[:, 1]
    if write:
        written = written + (2 * combine(p, b, r, context) - b)[:, None] * d
    last = torch.empty_like(written)
    for j, (groups, _) in enumerate(ROUTES):
        which = route == j
        if which.any():
            y, _ = step(
                net, written[which], backend, j, restrict(previous, which, groups)
            )
            last[which] = y
    return Trace(first, route, written, net.layer(last[:, None], 1)[:, 0])


def cost(j):
    groups, m = ROUTES[j]
    dots = sum(len(t) for t in rows(groups, m).values()) + 72
    # Per-group live history for the active token only, excluding convolution,
    # transient readout and possible streaming/release of the last update.
    return {
        "projection_dots": dots,
        "first_state": 24,
        "first_expansion": 42,
        "active_state": len(groups) * 12,
        "active_expansion": len(groups) * 7 * (3 + m),
    }


def maximum(a, b):
    assert torch.equal(a.route, b.route)
    return max((x - y).abs().max().item() for x, y in zip(a, b, strict=True))


def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=2)
    net = Dory(cfg, w, recurrent)
    rng = torch.Generator().manual_seed(seed + 10000)
    d = F.normalize(torch.randn(8, dtype=D, generator=rng), dim=0)
    x = torch.randn(256, 2, 8, dtype=D, generator=rng)
    r = (2 * torch.randint(4, (256,), generator=rng).to(D) - 3) / 4
    context = torch.randint(2, (256,), generator=rng).bool()
    err = 0.0
    for backend in [mat_step, expansion]:
        plain = run(
            net, x, d, r, context, backend, route=torch.full((len(x),), 4), write=False
        )
        native = net.layer(x, 0)
        err = max(
            err,
            (plain.first - native[:, 0]).abs().max().item(),
            (plain.last - net.layer(native, 1)[:, 1]).abs().max().item(),
        )
    report = {}
    for label, signal in [("raw", r), ("reversed", -r), ("zero", 0 * r)]:
        a = run(net, x, d, signal, context)
        b = run(net, x, d, signal, context, expansion)
        err = max(err, maximum(a, b))
        counts = a.route.bincount(minlength=4).tolist()
        report[label] = {
            "routes": counts,
            "dots": sum(t * cost(i)["projection_dots"] for i, t in enumerate(counts)),
            "sign_mismatch": int(((dot(a.last, d) > 0) != (dot(b.last, d) > 0)).sum()),
        }
    assert err <= TOL and report["raw"]["routes"] == report["reversed"]["routes"]
    return {"seed": seed, "max_error": err, "report": report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    trials = [trial(k) for k in range(4401001, 4401009)]
    print(
        json.dumps(
            {"costs": [cost(i) for i in range(5)], "trials": trials},
            sort_keys=True,
            separators=(",", ":"),
        )
    )

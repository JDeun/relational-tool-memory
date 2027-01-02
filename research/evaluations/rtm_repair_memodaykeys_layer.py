"""Post-RoPE role keys and independent values competing with native tokens."""

import math

import rtm_repair_memodaycontext_layer as scalar
import torch
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F

PATHS = ("internal", "external", "direct")
MODES = (
    "joint",
    "noEpisode",
    "noRelation",
    "swapKV",
    "swapValues",
    "equalKeys",
    "halfPrior",
)


class Memory(nn.Module):
    def __init__(self, tail):
        super().__init__()
        self.project = nn.Linear(tail.width, 8, bias=False)
        self.U = nn.Parameter(torch.randn(8, tail.groups, tail.dim))
        self.V = nn.Parameter(torch.randn(8, tail.groups, tail.dim) * 0.1)
        self.divisor = math.sqrt(8 * tail.dim) * tail.scale

    def keys(self, x):
        k = (self.project(x).tanh() @ self.U.flatten(1)).reshape(
            len(x), *self.U.shape[1:]
        )
        k = k / self.divisor
        return torch.stack((k, -k), dim=2)

    def values(self, pair):
        return self.V[pair].transpose(1, 2)


def mix(tail, sub, keys, values, mode="joint"):
    """Marginalize all original tokens into one term of a three-way softmax."""
    if mode not in MODES:
        raise ValueError("Invalid intervention")
    if mode == "swapKV":
        keys = keys.flip(2)
    if mode in ("swapKV", "swapValues"):
        values = values.flip(2)
    h = tail.heads
    group = h // tail.groups
    q = sub["query"].reshape(-1, h, 1, tail.dim)
    scores = (q * keys.repeat_interleave(group, dim=1)).sum(-1) * tail.scale - math.log(
        2
    )
    zero = torch.zeros_like(scores[:, :, :1])
    if mode == "noEpisode":
        scores = torch.cat([torch.full_like(zero, -torch.inf), scores[:, :, 1:]], 2)
    if mode == "noRelation":
        scores = torch.cat([scores[:, :, :1], torch.full_like(zero, -torch.inf)], 2)
    if mode == "equalKeys":
        scores = (torch.logsumexp(scores, 2, keepdim=True) - math.log(2)).expand(
            -1, -1, 2
        )
    if mode == "halfPrior":
        scores = torch.full_like(scores, -math.log(2))
    mass = torch.cat([zero, scores], 2).softmax(-1)
    original = sub["attended"].reshape(-1, h, tail.dim)
    value = values.repeat_interleave(group, dim=1)
    combined = mass[:, :, :1] * original + (mass[:, :, 1:, None] * value).sum(2)
    return combined.flatten(1), mass


def response(tail, sub, keys, values, path, mode="joint"):
    combined, mass = mix(tail, sub, keys, values, mode)
    source = tail.projected(sub, sub["attended"])
    change = tail.projected(sub, combined) - source
    if path == "internal":
        skip = sub["skip"] + change
        final = tail.replay(tail.before(skip), skip, sub["aux"])
        return tail.project(final), mass, final
    delta = change * rms(sub["final"]) / rms(source)
    if path == "external":
        return tail.external(sub["final"], delta), mass, delta
    if path == "direct":
        return tail.project(delta), mass, delta
    raise ValueError("Unknown path")


def fit(seed, path, tail, train, x, pair, y):
    if (
        path not in PATHS
        or x.shape != (128, tail.width)
        or pair.shape != (32, 2)
        or y.shape != (128, 32)
    ):
        raise ValueError("Training rows only")
    torch.manual_seed(seed)
    net = Memory(tail).to(x.device)
    opt = torch.optim.AdamW(
        [
            {"params": net.project.parameters(), "lr": 0.0015},
            {"params": [net.U], "lr": 0.015},
            {"params": [net.V], "lr": 0.04},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for step, ix in enumerate(scalar.schedule(seed, x.device)):
            if step in (256, 352):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            p, o = ix // 32, ix % 32
            l, _, _ = response(
                tail, pick(train, p), net.keys(x[p]), net.values(pair[o]), path
            )
            loss = F.cross_entropy(l, y[p, o])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)


@torch.no_grad()
def predict(net, tail, rec, keys, test, path, correction=None):
    traces = []
    for ix in torch.arange(len(keys) * len(test), device=keys.device).split(512):
        p, o = ix // len(test), ix % len(test)
        sub = pick(rec, p)
        k = keys[p]
        v = net.values(test[o])
        logits, mass, _ = response(tail, sub, k, v, path)
        d = {"main": logits, "mass": mass}
        if correction is not None:
            for mode in MODES[1:]:
                score, _, _ = response(tail, sub, k, v, path, mode)
                d[mode] = score
            for name, table in zip(("wrong", "restored"), correction, strict=True):
                val = net.values(table[o])
                l, weights, _ = response(tail, sub, keys[p], val, path)
                if not (
                    torch.equal(weights, mass) and torch.equal(v[:, :, 0], val[:, :, 0])
                ):
                    raise AssertionError(
                        "Wrong supplier changed a key or the individual memory"
                    )
                if name == "restored" and not (
                    torch.equal(keys[p], k)
                    and torch.equal(v, val)
                    and torch.equal(logits, l)
                ):
                    raise AssertionError("Failed restoration")
                d[name] = l
        traces.append(d)
    result = {
        k: torch.cat([r[k] for r in traces]).reshape(len(keys), len(test), -1)
        for k in traces[0]
    }
    weights = result["mass"].reshape(len(keys), len(test), tail.heads, 3)
    if not torch.equal(weights, weights[:, :1].expand_as(weights)):
        raise AssertionError("Keys depend on order")
    result["mass"] = weights[:, 0]
    return result

"""STEERAGE. Route a second Dory read through a learned, revisable matrix."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_lodestar as l
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_lodestar import g, require

T = torch.Tensor
cache = g.cache
TRAIN = ("matrix", "static", "nonlinear", "output")
PARAMETERS = 182


class Prediction(NamedTuple):
    mixture: T
    hazard: T
    route: T
    first: T
    second: T


def next_query(net, mem, slot):
    """Recompute the last convolution and its transport for the new query."""
    proj, packed, decay, beta = cache._project(net, slot)
    windows = torch.cat((mem.previous.tail, packed[:, None]), 1).transpose(1, 2)
    v, k, q = cache._parts(net, windows)
    n, m, h, f = v.shape
    gates = beta.reshape(n, m, h, 1)
    query = g.unit(q).repeat_interleave(h // q.size(1), dim=1) / math.sqrt(q.size(-1))
    offset = v.new_zeros(n, h, f)
    for j in reversed(range(m)):
        factor = (query * k[:, j]).sum(-1, keepdim=True) * gates[:, j]
        offset = offset + factor * v[:, j]
        query = query - k[:, j] * factor
    gate = F.silu(net.linear(cache._MIX + "z_proj", proj))
    return mem._replace(
        slot=slot, direction=query * decay.exp()[..., None], offset=offset, gate=gate
    )


def position(net, route):
    """At most two adjacent embeddings contribute to the replacement slot."""
    basis = net.w["model.embed_tokens.weight"]
    center = basis[8]
    return (
        center
        + F.relu(-route[:, None]) * (basis[7] - center)
        + F.relu(route[:, None]) * (basis[9] - center)
    )


def factors(x, theta, key):
    a = (x @ theta[:24].view(12, 2)).tanh()
    if key == "remove":
        a = a * 0
    if key == "reverse":
        a = -a
    return a, theta[24:48].view(4, 3, 2), theta[48:64].view(4, 2, 2)


def materialize(parts):
    a, left, right = parts
    return (left[None] * a[:, None, None, :]) @ right[None]


def read(net, mem, state, parts, mode):
    if mode == "literal":
        slot = cache.finish(net, cache.Cache(mem.previous.tail, state), mem.slot)
        return net.layer(slot[:, None], 1)[:, 0]
    raw = mem.offset + (state * mem.direction[..., None]).sum(-2)
    if mode == "exact":
        a, left, right = parts
        amp = (mem.direction[..., None] * left).sum(-2) * a[:, None]
        raw = raw + (amp[..., None] * right).sum(-2)
    return g.end(net, mem, raw)


def redirect(first, cal, theta, key):
    u = theta[64:76]
    if key == "noFeedback":
        first = torch.zeros_like(first)
    return (first @ u[:8] + cal @ u[8:]).tanh()


def finish(mean, first, second, route, theta):
    scores = torch.cat((mean, second), 1) @ theta[76:172].view(16, 6)
    hazard = (second @ theta[172:180] + route * theta[180] + theta[181]).sigmoid()
    return Prediction(scores.softmax(-1), hazard, route, first, second)


def direct(x, theta):
    inner = (x @ theta[:36].reshape(12, 3) + theta[36:39]).tanh()
    return inner @ theta[39:63].reshape(3, 8) + theta[63]


def predict(net, mem, cal, theta, key):
    x = torch.cat((mem.x, cal), 1)
    if key in ("nonlinear", "output"):
        first = direct(x, theta)
        if key == "output":
            first = first + g.respond(net, mem, theta, "output")
        return finish(mem.mean, first, first, redirect(first, cal, theta, key), theta)
    parts = factors(x, theta, key)
    state = mem.previous.state
    if key != "exact":
        state = state + materialize(parts)
    first = read(net, mem, state, parts, key)
    r = redirect(first, cal, theta, key)
    location = 0 * r if key in ("static", "center") else r
    slot = position(net, location)
    second_mem = (
        mem._replace(slot=slot) if key == "literal" else next_query(net, mem, slot)
    )
    second = read(net, second_mem, state, parts, key)
    return finish(mem.mean, first, second, r, theta)


def loss(model, old, target, kernel):
    normal = model.mixture @ kernel
    flipped = normal.view(-1, 3, 3).flip(2).reshape(-1, 9)
    after = normal + model.hazard[:, None] * (flipped - normal)
    return -(old * normal.log() + target * after.log()).sum(1).mean()


@torch.enable_grad()
def fit(net, mem, cal, old, target, key):
    theta = (
        0.12 * torch.arange(1, PARAMETERS + 1, dtype=g.DT).square().sin()
    ).requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.025, foreach=False)
    kernel = g.emission()
    for _ in range(96):
        optimizer.zero_grad(set_to_none=True)
        pred = predict(net, mem, cal, theta, key)
        error = loss(pred, old, target, kernel)
        error.backward()
        optimizer.step()
    require(bool(theta.isfinite().all()), "Training instability")
    return theta.detach()


def train(seed):
    net = g.network(seed)
    data = l.context(seed, True)
    raw, res = l.cohorts(data, seed)
    counts = g.history(data.log)
    mem = g.memory(net, g.statistics(counts).repeat(2, 1))
    cal = torch.cat(
        [l.features(data.signals[k], k == "pair") for k in ("single", "pair")]
    )
    return {
        key: fit(net, mem, cal, raw.repeat(2, 1), res.repeat(2, 1), key).tolist()
        for key in TRAIN
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: train(seed) for seed in l.SEEDS}, sort_keys=True, allow_nan=False
        )
    )

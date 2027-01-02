"""GALLEON. Write uncertainty into the recurrent matrix after storing the means."""

import json
import math
from itertools import combinations, pairwise
from typing import NamedTuple

import rtm_repair_memodaydory_cranse_cache as cache
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_foresheet import rates
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_wake import fixture

DT = torch.float64
T = torch.Tensor
SEEDS = range(1601101, 1601106)
HEADS = ("matrix", "mean", "nonlinear", "output", "linear")
SUPPORT = rates()


def require(flag, message):
    if not flag:
        raise ArithmeticError(message)


def network(seed):
    config, weights, _ = fixture(seed)
    return Dory(config, weights, recurrent)


def grid():
    return (
        torch.tensor(
            [
                [b - a - 1 for a, b in pairwise((-1, *cuts, 13))]
                for cuts in combinations(range(13), 5)
            ],
            dtype=DT,
        )
        / 8
    )


def families(seed, start, size):
    groups = grid()
    order = torch.randperm(
        len(groups), generator=torch.Generator().manual_seed(seed * 100 + 61)
    )
    return groups[order[start : start + size]]


def states(weights, tools, generator):
    index = torch.multinomial(weights, tools, replacement=True, generator=generator)
    return SUPPORT[index]


def collect(weights, tools, seed):
    """Two verified events per old tool. Labels and sensor outcomes stay paired."""
    generator = torch.Generator().manual_seed(seed)
    law = states(weights, tools, generator)
    draw = torch.rand(*law.shape, 2, dtype=DT, generator=generator)
    pairs = (draw < law[..., None]).long()
    f, error = pairs.unbind(2)
    return torch.stack([f, f ^ error], dim=2)


def history(log):
    f, raw = log.unbind(2)
    code = 3 * f.sum(-1) + (f ^ raw).sum(-1)
    return torch.zeros(len(log), 9, dtype=DT).scatter_add_(
        1, code, torch.ones_like(code, dtype=DT)
    )


def emission():
    """The state-conditional law of a pair of counts in 0,1,2."""
    p, e = SUPPORT.T

    def counts(t):
        return torch.stack([(1 - t) ** 2, 2 * t * (1 - t), t * t], 1)

    return (counts(p)[:, :, None] * counts(e)[:, None]).flatten(1)


def population(counts, base=None):
    if base is None:
        atoms = grid()
        base = (atoms, (atoms @ emission()).log().T.contiguous())
    return (counts @ base[1]).softmax(-1) @ base[0]


def instruments():
    """Polynomials of the two binomial counts, scaled to the support."""

    def design(offset, scale):
        count = torch.arange(3, dtype=DT)
        first = (count / 2 - offset) / scale
        second = ((count == 2).double() - offset * count + offset**2) / scale**2
        return torch.stack([torch.ones_like(count), first, second], 1)

    x, y = design(0.5, 0.375), design(0.25, 0.125)
    return (x[:, None, :, None] * y[None, :, None, :]).reshape(9, 9)


def statistics(counts, basis=None):
    prob = counts / counts.sum(-1, keepdim=True)
    mat = prob @ (instruments() if basis is None else basis)
    _, e, ee, p, pe, pee, pp, ppe, ppee = mat.unbind(-1)
    return torch.stack(
        [
            p,
            e,
            pp - p * p - 0.5,
            pe - p * e,
            ppe - pp * e,
            (ee - e * e - 1) / 4,
            (pee - p * ee) / 4,
            (ppee - pp * ee) / 4,
        ],
        1,
    )


class Memory(NamedTuple):
    x: T
    mean: T
    slot: T
    previous: cache.Cache
    direction: T
    offset: T
    gate: T


def memory(net, x):
    a, b = x[:, :2].unbind(-1)
    one = torch.ones_like(a)
    mean = torch.stack([a, b, a * b, a * a, b * b, one, a.abs(), b.abs()], 1)
    basis = net.w["model.embed_tokens.weight"]
    prefix = torch.stack(
        [
            basis[1] + a[:, None] * basis[5],
            basis[2] + b[:, None] * basis[6],
            basis[3] + 0.2 * mean,
        ],
        1,
    )
    slot = basis[4].expand(len(a), -1)
    previous = cache.prepare(net, prefix)
    proj, packed, decay, beta = cache._project(net, slot)
    windows = torch.cat((previous.tail, packed[:, None]), 1).transpose(1, 2)
    v, k, q = cache._parts(net, windows)
    n, m, h, f = v.shape
    gates = beta.reshape(n, m, h, 1)
    query = unit(q).repeat_interleave(h // q.size(1), dim=1) / math.sqrt(q.size(-1))
    offset = v.new_zeros(n, h, f)
    for j in reversed(range(m)):
        factor = (query * k[:, j]).sum(-1, keepdim=True) * gates[:, j]
        offset = offset + factor * v[:, j]
        query = query - k[:, j] * factor
    direction = query * decay.exp()[..., None]
    gate = F.silu(net.linear(cache._MIX + "z_proj", proj))
    return Memory(x, mean, slot, previous, direction, offset, gate)


def change(mem, theta, variant):
    x = mem.x[:, 2:]
    if variant == "noCov":
        x = x.clone()
        x[:, [1, 2, 4, 5]] = 0
    if variant == "noVariance":
        x = x.clone()
        x[:, [0, 3]] = 0
    activation = torch.tanh(x @ theta[:12].reshape(6, 2))
    if variant == "remove":
        activation = torch.zeros_like(activation)
    if variant == "reverse":
        activation = -activation
    left = theta[12:36].reshape(4, 3, 2)
    right = theta[36:52].reshape(4, 2, 2)
    return activation, left, right


def write(mem, theta, variant="matrix"):
    a, left, right = change(mem, theta, variant)
    return (left[None] * a[:, None, None, :]) @ right[None]


def end(net, mem, out):
    size = len(out)
    grouped = net.norm((out.reshape(size, 8) * mem.gate).reshape(size, 2, 4))
    h = mem.slot + net.linear(
        cache._MIX + "out_proj",
        grouped.reshape(size, 8) * net.w[cache._MIX + "norm.weight"],
    )
    return net.layer(h[:, None], 1)[:, 0]


def respond(net, mem, theta, key):
    state = mem.previous.state
    if key == "exact":
        a, left, right = change(mem, theta, key)
        projected = (left[None] * mem.direction[..., None]).sum(-2) * a[:, None]
        extra = (projected[..., None] * right[None]).sum(-2)
        raw = mem.offset + (state * mem.direction[..., None]).sum(-2) + extra
    else:
        if key not in ("mean", "output", "nonlinear"):
            state = state + write(mem, theta, key)
        raw = mem.offset + (state * mem.direction[..., None]).sum(-2)
    return end(net, mem, raw)


def estimate(net, mem, theta, key, forward=False):
    if forward:
        state = mem.previous.state + write(mem, theta, key)
        h = cache.finish(net, cache.Cache(mem.previous.tail, state), mem.slot)
        hidden = net.layer(h[:, None], 1)[:, 0]
    elif key == "nonlinear":
        hidden = mem.x.new_zeros(len(mem.x), 8)
    else:
        hidden = respond(net, mem, theta, key)
    if key in ("output", "nonlinear"):
        hidden = hidden + (
            mem.x @ theta[:24].reshape(8, 3) + theta[24:27]
        ).tanh() @ theta[27:51].reshape(3, 8)
    return (torch.cat((mem.mean, hidden), 1) @ theta[52:].view(16, 6)).softmax(-1)


def predict(net, counts, theta, key):
    if key == "population":
        return population(counts)
    if key == "linear":
        return ((counts / counts.sum(1, keepdim=True)) @ theta.reshape(9, 6)).softmax(
            -1
        )
    mem = memory(net, statistics(counts))
    return estimate(net, mem, theta, key)


@torch.enable_grad()
def fit(net, inputs, train_counts, validation_counts, key):
    if key == "linear":
        seed = torch.zeros(54, dtype=DT)
    else:
        seed = torch.zeros(148, dtype=DT)
        seed[:52] = 0.12 * torch.sin(torch.arange(1, 53, dtype=DT) ** 2)
    theta = seed.clone().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.025, foreach=False)
    law = emission()
    target = validation_counts / validation_counts.sum(1, keepdim=True)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        weights = (
            predict(net, train_counts, theta, key)
            if key == "linear"
            else estimate(net, inputs, theta, key)
        )
        loss = -(target * (weights @ law).log()).sum(1).mean()
        loss.backward()
        optimizer.step()
    require(theta.isfinite().all(), "Unstable coefficients")
    return theta.detach()


@torch.no_grad()
def train(seed):
    net = network(seed)
    family = families(seed, 0, 512)
    log = collect(family, 64, seed * 100 + 62)
    labels = collect(family, 256, seed * 100 + 63)
    counts = history(log)
    mem = memory(net, statistics(counts))
    return {k: fit(net, mem, counts, history(labels), k).tolist() for k in HEADS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({i: train(i) for i in SEEDS}, sort_keys=True, allow_nan=False))

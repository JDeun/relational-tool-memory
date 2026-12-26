"""CUTTER. Learn a two-bit code before the random diagnostic is revealed."""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_clinker as c
import torch
from rtm_repair_memodaydory_chock import cache
from rtm_repair_memodaydory_clinker import p, w
from rtm_repair_memodaydory_coaster import require

SEEDS = range(1591101, 1591106)
HEADS = ("early", "present", "late", "gate", "sum", "output")
BITS = torch.tensor(list(product((0, 1), repeat=2)))
CONTEXT = torch.tensor([0.25, 0.5, 0.75], dtype=torch.double)
T = torch.Tensor


class Record(NamedTuple):
    c: T
    s: T
    context: T


class Truth(NamedTuple):
    final: T
    reply: T
    onset: T
    changed: T
    audit: T
    time: T


class Bank(NamedTuple):
    posterior: T
    prob: T
    matrix: T


def environment(seed, split, contexts=None):
    rng = torch.Generator().manual_seed(seed * 100000 + 9000 + split)

    def draw(n, *shape):
        return torch.randint(n, shape, generator=rng)

    z = draw(3, 8) if contexts is None else contexts
    n = len(z)
    f = (draw(4, n) < z + 1).long()
    base = draw(2, n)
    onset = 1 + draw(3, n)
    active = (torch.arange(4) >= onset[:, None]).long()
    true = base[:, None] ^ (active & f[:, None])
    observed = true ^ (active & (1 - f[:, None]))
    reply = draw(2, n, 2)
    signal = observed[:, :, None] ^ reply[:, None] ^ (draw(4, n, 4, 2) == 0).long()
    ref = observed ^ (draw(4, n, 4) == 0).long()
    audit = true[:, 1:] ^ (draw(8, n, 3) == 0).long()
    time = draw(3, n) + 1
    return Record(ref, signal, z), Truth(true[:, -1], reply, onset, f, audit, time)


def propensity(z, k, discrepancy):
    moment = k * (16 * discrepancy - 5)
    return torch.stack(
        [1 - 3 * moment[z == i].double().mean() / 28 for i in range(3)]
    ).clamp(0, 1)


def learn_rate(seed):
    log, y = environment(seed, 0, torch.arange(3).repeat_interleave(192))
    rows = torch.arange(len(y.time))
    k = y.time
    mismatch = log.c[rows, k] ^ y.audit[rows, k - 1]
    return propensity(log.context, k, mismatch)


def table(pi, modes):
    # The unknown 11 outputs are stored in the low bits of the posterior index.
    count = 2 ** len(modes)
    known = (p.first(modes) > 0).long()
    index = (known * (2 ** torch.arange(len(modes) - 1, -1, -1))[:, None]).sum(0)
    hot = torch.eye(count, dtype=torch.double)[index]
    out = pi.new_zeros(*pi.shape[:-1], 4, count)
    for g, q in enumerate(pi.chunk(2, dim=-1)):
        effect = torch.cat((q.sum(-1)[..., None, None] * hot, q[..., None, :]), dim=-2)
        out += effect[..., torch.arange(4) ^ (2 * g), :]
    return out


def bank(log, rate, modes):
    # Latent order in rows is B,T,F,R. Do not use the unrequested mode.
    n = len(modes)
    states = torch.tensor(
        list(product(range(2), range(1, 4), range(2), *([range(2)] * n)))
    )
    b, t, f = states[:, :3].T
    on = (torch.arange(4) >= t[:, None]).long()
    m = b[:, None] ^ on
    u = (
        log.s[:, :, list(modes)][:, None]
        ^ m[None, :, :, None]
        ^ states[None, :, None, 3:]
    ).sum((2, 3))
    v = (log.c[:, None] ^ m).sum(-1)
    likelihood = 3.0 ** (4 * (n + 1) - u - v).double()
    z = rate[log.context][:, None]
    mass = likelihood * torch.where(f.bool(), z, 1 - z)
    mass = mass / mass.sum(-1, keepdim=True)
    direction = b[:, None] ^ (on[:, 1:] & f[:, None])
    one = 0.125 + 0.75 * direction.double()
    branches = torch.cat(
        (one.new_ones(len(b), 1), torch.stack((1 - one, one), 2).flatten(1)), 1
    )
    code = (b ^ f) * 2**n + (states[:, 3:] * (2 ** torch.arange(n - 1, -1, -1))).sum(-1)
    mapping = (
        branches[:, :, None]
        * torch.eye(2 ** (1 + n), dtype=torch.double)[code, None, :]
    )
    y = (mass @ mapping.flatten(1)).unflatten(1, (7, -1))
    prob = y.sum(2)
    pi = y / prob[:, :, None]
    return Bank(pi, prob, table(pi, modes))


def text(seed, split):
    # Only x, grouping attributes and (in training/scoring) true displays are used.
    # Discard the legacy simulation of downstream measurement noise entirely.
    env = p.World(torch.zeros(8, 4, 3, dtype=torch.long), None, None, None)
    return c.scenes(seed, split, env)


def source(seed, start, size):
    for i in range(start, start + size):
        log, target = environment(seed, i)
        for name, view in text(seed, i).items():
            yield i, name, view, log, target


def book(epsilon=0.125):
    return c.masses(epsilon + (1 - 2 * epsilon) * BITS.double())


def score_grid(bank, epsilon=0.125):
    return (book(epsilon) @ bank.matrix).transpose(1, 2)


def risk(b):
    # Expected squared distance for each true display and reconstructed code.
    outcome = b.matrix.transpose(1, 2)
    pred = score_grid(b)
    distance = (outcome[:, :, None] - pred[:, None]).square().sum(-1)
    now = distance[:, :, :, 0]
    future = (distance[:, :, :, 1:] * b.prob[:, None, None, 1:]).sum(-1) / 3
    return now, (now + future) / 2


def feature(raw, b, modes, ids):
    x = c.relation(b.posterior[:, 0], p.first(modes))
    return c.Features(*raw, x[ids])


def residual(net, d, theta, key, variant="normal", explicit=False):
    z = c.write(d, theta, variant)
    if key in ("early", "late", "present"):
        layout = c.layout(d.cue, z, "late" if key == "late" else "early")
        if explicit:
            return cache.finish(net, cache.prepare(net, layout), d.r) - d.r
        return net.layer(torch.cat((layout, d.r[:, None]), 1), 0)[:, -1] - d.r
    if key == "gate":
        return z.tanh() * d.r
    if key == "sum":
        return (z + d.r).tanh()
    if key == "output":
        return z * d.clean
    raise ValueError(key)


def scores(net, d, theta, key, variant="normal", explicit=False):
    extra = residual(net, d, theta, key, variant, explicit)
    a, b, bias = theta[32:].split((32, 32, 4))
    base = d.logits @ BITS.double().T
    return base + d.r @ a.reshape(8, 4) + extra @ b.reshape(8, 4) + bias


def kind(modes):
    return "single" if len(modes) == 1 else "joint"


def workset(seed, net, coeff):
    store = {"single": [], "joint": []}
    for _, _, v, log, _ in source(seed, 2, 4):
        raw = c.features(net, v.x, coeff)
        truth = c.cw.setting(v.displayed)
        for modes in p.REQUESTS:
            b = bank(log, coeff["rate"], modes)
            costs = [x[v.tools, truth] for x in risk(b)]
            d = feature(raw, b, modes, v.tools)
            store[kind(modes)].append((*d, *costs))
    for group, examples in store.items():
        *d, now, after = [torch.cat(items) for items in zip(*examples, strict=True)]
        yield group, c.Features(*d), now, after


@torch.enable_grad()
def fit(net, d, costs, key):
    init = p.ch.prior(4)
    theta = init.clone().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.02, foreach=False)
    for _ in range(32):
        optimizer.zero_grad(set_to_none=True)
        probs = scores(net, d, theta, key).softmax(-1)
        objective = (probs * costs).sum(1).mean() + 0.001 * (
            theta - init
        ).square().sum()
        objective.backward()
        optimizer.step()
    return theta.detach()


@torch.no_grad()
def train(seed):
    net = w.fit.network(seed)
    _, _, coeff = c.fit_reader(text(seed, 1))
    coeff["rate"] = learn_rate(seed)
    for group, d, now, after in workset(seed, net, coeff):
        for key in HEADS:
            coeff[group + key] = fit(net, d, now if key == "present" else after, key)
    require(all(x.isfinite().all() for x in coeff.values()), "Nonfinite model")
    return {k: v.tolist() for k, v in coeff.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({i: train(i) for i in SEEDS}, sort_keys=True, allow_nan=False))

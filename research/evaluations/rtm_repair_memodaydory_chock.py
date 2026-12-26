"""CHOCK. Keep the input estimate; write an observed relation before reading it."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_windrose as w
import torch
from rtm_repair_memodaydory_deckread import cache, cw, law, sp

SEEDS = range(1561101, 1561106)
HEADS = ("internal", "sum", "mean", "productGate", "output", "empty")
KINDS = ("single", "joint")


class Input(NamedTuple):
    cue: torch.Tensor
    p: torch.Tensor
    bins: torch.Tensor
    channel: torch.Tensor
    clean: torch.Tensor


class Sample(NamedTuple):
    mass: torch.Tensor
    code: torch.Tensor
    read: torch.Tensor
    cue: torch.Tensor
    clean: torch.Tensor
    index: torch.Tensor
    base: torch.Tensor
    memory: cache.Cache


def inputs(net, x, tools, history, c, read=None, folds=None):
    # No relation or setting-11 responses enter the input branch.
    if read is None:
        read = law.g._read(
            x[:, :19].contiguous(), c["theta"].expand(len(x), -1), law.g._paths()
        )
        folds = c["table"].expand(len(x), -1, -1, -1)
    weight = law.posterior(history[:, :4])[tools]
    bins = law.mix(folds, read.hard_logits, weight)
    est = law.law.Estimate(
        read.hard_logits, read.logits, bins, law.law.independent(bins)
    )
    return Input(
        w.fit.cues(read),
        w.fit.df.r.transport(est).joint,
        bins,
        w.channel(read.hard_logits, weight),
        net.layer(x, 0)[:, -1],
    )


def project(p, index, count):
    return p.new_zeros((len(p), count)).scatter_add(1, index, p)


def design(e, mem, t, rows):
    if t.ndim == 2 and t.shape[1:] == (4,):
        code = t
        index = (t > 0).long()
        count = 2
    elif t.ndim == 3 and t.shape[1:] == (2, 4):
        code = (2 * t[:, 0] + t[:, 1]) / 3
        index = w.code(t)
        count = 4
    else:
        raise ValueError("One or two relations required")
    p = e.p[rows]
    r = torch.cat((e.bins[rows] - p, e.channel[rows] - p), 1)
    return Sample(
        p,
        code,
        r,
        e.cue[rows],
        e.clean[rows],
        index,
        project(p, index, count),
        cache.Cache(*(a[rows] for a in mem)),
    )


def advance(net, mem, z):
    """Write one intervening token. Gradients reach the rank-two write via the next read."""
    _, packed, decay, beta = cache._project(net, z)
    window = torch.cat((mem.tail, packed[:, None]), 1)
    v, key, _ = cache._parts(net, window.transpose(1, 2))
    b, m, n, _ = v.shape
    state = mem.state * decay.exp()[..., None, None]
    gates = beta.reshape(b, m, n, 1)
    for j in range(m):
        k = key[:, j, :, :, None]
        target = gates[:, j] * (v[:, j] - (state * k).sum(-2))
        state = state + k * target.unsqueeze(-2)
    return cache.Cache(window[:, 1:], state)


def write(d, theta, kind="internal"):
    x = torch.cat((d.mass, -d.code if kind == "reversed" else d.code), 1)
    if kind == "removed":
        return torch.zeros_like(x)
    return sp.slot(x, theta)


def response(p, r, extra, theta):
    k = p.size(1)
    w1, w2, bias = theta[32:].split((8 * k, 8 * k, k))
    logits = p.clamp_min(1e-30).log() + r @ w1.view(8, k) + extra @ w2.view(8, k) + bias
    return logits.masked_fill(p == 0, -torch.inf).softmax(1)


def predict(net, d, theta, kind):
    z = write(d, theta, kind)
    r = d.read
    if kind == "sum":
        extra = (z + r).tanh()
    elif kind == "mean":
        extra = (z + r + d.cue.mean(1)).tanh()
    elif kind == "productGate":
        extra = z.tanh() * r
    elif kind == "output":
        extra = z * d.clean
    elif kind in ("internal", "empty", "removed", "reversed"):
        mem = d.memory
        if kind == "empty":
            mem = cache.Cache(*(torch.zeros_like(x) for x in mem))
        extra = sp.differentiable(net, advance(net, mem, z), r) - r
    else:
        raise ValueError(kind)
    return response(d.base, r, extra, theta)


def layouts(first):
    if first.ndim == 2 and first.size(1) == 3:
        last = first.new_tensor([-1, 1])[None, :, None].expand(len(first), -1, -1)
        return torch.cat((first[:, None].expand(-1, 2, -1), last), 2)
    return w.hypotheses(first)


def relation(events):
    fit = cw.br.infer(*events)
    if fit is None:
        raise ArithmeticError("Not identified")
    n = 4 if any(x.setting == 3 for x in events[0]) else 3
    return [2 * fit.predict(i) - 1 for i in range(n)]


def single(events):
    """One history per tool; no joint layout, mode identifier or partner."""
    return torch.tensor([relation(ev) for ev in events], dtype=torch.double)


def column(data, i):
    return tuple(pair[i] for pair in data)


def gather(net, seed, scenes, c, oof=None, folds=None):
    hist = law.evidence(seed, 0)
    samples = []
    labels = []
    ids = []
    for i, k in enumerate(law.PANELS):
        v = scenes[k]
        read = f = None
        if oof is not None:
            cut = slice(i * len(v.x), (i + 1) * len(v.x))
            read = type(oof)(*(z[cut] for z in oof))
            f = folds[cut]
        samples.append(inputs(net, v.x, v.tools, hist[k], c, read, f))
        labels.append(cw.setting(v.forced))
        ids.append(v.tools)
    e = Input(*(torch.cat(x) for x in zip(*samples, strict=True)))
    y, tools = torch.cat(labels), torch.cat(ids)
    mem = w.fit.ff.stream(net, e.cue)
    events = w.fit.source(seed, 0).original
    separate = torch.cat([layouts(single(column(events, j)))[tools] for j in (0, 1)], 0)
    joint = layouts(w.first_three(events))[tools]
    out = {}
    for kind, table in zip(KINDS, (separate, joint), strict=True):
        rows = (
            torch.arange(len(y))
            .repeat(len(table) // len(y))
            .repeat_interleave(table.size(1))
        )
        d = design(e, mem, table.flatten(0, 1), rows)
        target = d.index.gather(1, y[rows, None])
        out[kind] = (d, target)
    return out


def loss(p, target):
    return -p.gather(1, target).clamp_min(1e-30).log().mean()


def prior(count):
    w0 = torch.zeros(32 + 17 * count, dtype=torch.double)
    w0[:16] = sp.prior()[:16]
    return w0


@torch.enable_grad()
def train(net, d, target, key):
    first = prior(d.base.shape[1])
    weights = first.clone().requires_grad_()
    opt = torch.optim.Adam([weights], lr=0.02, foreach=False)
    for _ in range(48):
        opt.zero_grad(set_to_none=True)
        obj = (
            loss(predict(net, d, weights, key), target)
            + 0.001 * (weights - first).square().sum()
        )
        obj.backward()
        opt.step()
    return weights.detach()


def calibrate(p, pred, target):
    losses = torch.stack([loss(torch.lerp(p, pred, i / 16), target) for i in range(17)])
    return losses.argmin().double() / 16, losses


@torch.no_grad()
def trial(seed):
    net = w.fit.network(seed)
    scenes = law.scene(seed, 0, ordinary=True)
    oof, folds, c = w.fit.maps(scenes)
    trainset = gather(net, seed, scenes, c, oof, folds)
    other = seed + 10000000
    panel = gather(net, other, law.scene(other, 0, ordinary=True), c)
    for kind in KINDS:
        t, y = trainset[kind]
        a, b = panel[kind]
        for key in HEADS:
            name = kind + key
            theta = c[name] = train(net, t, y, key)
            pred = predict(net, a, theta, key)
            c[name + "Alpha"], c[name + "Losses"] = calibrate(a.base, pred, b)
    if not all(x.isfinite().all() for x in c.values()):
        raise ArithmeticError("Numerical error")
    return {k: v.tolist() for k, v in c.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: trial(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )

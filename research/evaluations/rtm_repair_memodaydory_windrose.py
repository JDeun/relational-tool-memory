"""WINDROSE. Latent beliefs for two requests under four possible replies."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_scantling as fit
import torch
from rtm_repair_memodaydory_deckread import cache, cw, law, sp

SEEDS = range(1551101, 1551106)
HEADS = ("internal", "nonlinear", "cueDirect", "output", "empty", "blind")


class Evidence(NamedTuple):
    x: torch.Tensor
    cue: torch.Tensor
    p: torch.Tensor
    bins: torch.Tensor
    channel: torch.Tensor
    tables: torch.Tensor


class Design(NamedTuple):
    mass: torch.Tensor
    code: torch.Tensor
    index: torch.Tensor
    prefix: cache.Cache
    mean: torch.Tensor
    clean: torch.Tensor


def first_three(original):
    if any(e.setting == 3 for pair in original for events, _ in pair for e in events):
        raise ValueError("Unseen setting required")
    return cw.infer(original)[:, :, :3]


def hypotheses(first):
    if first.shape[1:] != (2, 3):
        raise ValueError("Only the observed settings may be supplied")
    last = first.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    return torch.cat(
        (
            first[:, None].expand(-1, 4, -1, -1),
            last[None, :, :, None].expand(len(first), -1, -1, -1),
        ),
        3,
    )


def code(t):
    return 2 * (t[..., 0, :] > 0).long() + (t[..., 1, :] > 0).long()


def channel(hard, posterior):
    indep = posterior.new_tensor([9, 3, 3, 1]) / 16
    shared = posterior.new_tensor([3, 0, 0, 1]) / 4
    weights = torch.lerp(indep, shared, posterior[:, None])
    return weights.gather(1, cw.setting(hard)[:, None] ^ torch.arange(4))


def evidence(x, tools, history, alternatives, c, read=None, folds=None):
    if read is None:
        read = law.g._read(
            x[:, :19].contiguous(), c["theta"].expand(len(x), -1), law.g._paths()
        )
        folds = c["table"].expand(len(x), -1, -1, -1)
    # Only the four historical pairs participate in this estimate.
    posterior = law.posterior(history[:, :4])[tools]
    bins = law.mix(folds, read.hard_logits, posterior)
    est = law.law.Estimate(
        read.hard_logits, read.logits, bins, law.law.independent(bins)
    )
    return Evidence(
        x,
        fit.cues(read),
        fit.df.r.transport(est).joint,
        bins,
        channel(read.hard_logits, posterior),
        alternatives[tools],
    )


def repeat(x):
    return x.repeat_interleave(4, 0)


def design(net, e):
    t = e.tables.flatten(0, 1)
    prefix = cache.Cache(*(repeat(x) for x in fit.ff.stream(net, e.cue)))
    return Design(
        repeat(e.p),
        (2 * t[:, 0] + t[:, 1]) / 3,
        code(t),
        prefix,
        repeat(e.cue.mean(1)),
        repeat(net.layer(e.x, 0)[:, -1]),
    )


def raw(p, relation):
    return torch.cat((p, p * relation), 1)


def latent(p, z, extra, w):
    return (
        p.clamp_min(1e-6).log()
        + z @ w[32:64].view(8, 4)
        + extra @ w[64:96].view(8, 4)
        + w[96:]
    ).softmax(1)


def predict(net, d, w, kind):
    r = d.code if kind != "blind" else torch.zeros_like(d.code)
    z = sp.slot(raw(d.mass, r), w)
    if kind == "nonlinear":
        extra = torch.tanh(z)
    elif kind == "cueDirect":
        extra = torch.tanh(z + d.mean)
    elif kind == "output":
        extra = d.clean * z
    elif kind in ("internal", "empty", "blind", "removed", "reversed"):
        prefix = d.prefix
        if kind == "empty":
            prefix = cache.Cache(*(torch.zeros_like(x) for x in prefix))
        if kind == "removed":
            z = torch.zeros_like(z)
        if kind == "reversed":
            z = -z
        extra = sp.differentiable(net, prefix, z) - z
    else:
        raise ValueError(kind)
    return latent(d.mass, z, extra, w)


def push(q, index):
    return torch.zeros_like(q).scatter_add(1, index, q)


def loss(q, index, y):
    hit = index == index.gather(1, y[:, None])
    return -0.5 * (q.gather(1, y[:, None]).log().mean() + (q * hit).sum(1).log().mean())


def prior():
    w = torch.zeros(100, dtype=torch.float64)
    w[:16] = sp.prior()[:16]
    return w


@torch.enable_grad()
def learn(net, d, y, key):
    init = prior()
    w = init.clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.02, foreach=False)
    for _ in range(64):
        opt.zero_grad(set_to_none=True)
        value = (
            loss(predict(net, d, w, key), d.index, y)
            + 0.001 * (w - init).square().sum()
        )
        value.backward()
        opt.step()
    return w.detach()


def calibrate(p, q, index, y):
    losses = torch.stack([loss(torch.lerp(p, q, a / 16), index, y) for a in range(17)])
    return losses.argmin().double() / 16, losses


def dataset(net, seed, scenes, c, oof=None, folds=None):
    tables = hypotheses(first_three(fit.source(seed, 0).original))
    hist = law.evidence(seed, 0)
    inputs = []
    labels = []
    for i, k in enumerate(law.PANELS):
        v = scenes[k]
        r = f = None
        if oof is not None:
            cut = slice(i * len(v.x), (i + 1) * len(v.x))
            r = type(oof)(*(x[cut] for x in oof))
            f = folds[cut]
        inputs.append(evidence(v.x, v.tools, hist[k], tables, c, r, f))
        labels.append(cw.setting(v.forced))
    e = Evidence(*(torch.cat(row) for row in zip(*inputs, strict=True)))
    return design(net, e), repeat(torch.cat(labels))


@torch.no_grad()
def trial(seed):
    net = fit.network(seed)
    scenes = law.scene(seed, 0, ordinary=True)
    oof, folds, c = fit.maps(scenes)
    d, y = dataset(net, seed, scenes, c, oof, folds)
    other = seed + 10000000
    a, b = dataset(net, other, law.scene(other, 0, ordinary=True), c)
    for k in HEADS:
        w = c[k] = learn(net, d, y, k)
        c[k + "Alpha"], c[k + "Losses"] = calibrate(
            a.mass, predict(net, a, w, k), a.index, b
        )
    if not all(torch.isfinite(x).all() for x in c.values()):
        raise ArithmeticError("Nonfinite parameters")
    return {k: x.tolist() for k, x in c.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: trial(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )

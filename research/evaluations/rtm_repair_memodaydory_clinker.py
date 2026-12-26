"""CLINKER. Write a learned relation before or after the cues, then keep one short code."""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_pelorus as p
import torch
from rtm_repair_memodaydory_chock import cw, law, sp, w
from rtm_repair_memodaydory_coaster import require

SEEDS = range(1581101, 1581106)
BITS = (4, 6)
POSITIONS = {"early": 0, "middle": 2, "late": 3}
HEADS = (*POSITIONS, "sum", "gate", "output")
T = torch.Tensor


class Scene(NamedTuple):
    x: T
    tools: T
    forced: T
    correction: T
    order: T
    gap: T
    displayed: T
    strength: T
    errors: T


def scenes(seed, split, env):
    """The simulator owns all true displays, measurement errors and positions."""
    rng = torch.Generator().manual_seed(1000 * seed + 925 + split)

    def draw(n, *shape):
        return torch.randint(n, shape, generator=rng)

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.double, generator=rng)

    items = list(product(range(8), (-1, 1), (-1, 1), range(2), range(2)))
    tools, u, v, edit, word = torch.tensor(items).T
    count = len(tools)
    signs = torch.stack([u, v], 1)
    shown = signs * (1 - 2 * edit[:, None])
    strength = draw(2, count // 2).repeat_interleave(2)
    scale = 0.32 + 0.53 * strength.double()
    reverse = word ^ draw(2, count // 2).repeat_interleave(2)
    # The display is drawn independently of G. Conditional on G=1, the
    # sensor shares its two errors. Apply G to the first bit in p.target.
    err = (draw(4, count // 2, 2) == 0).long().repeat_interleave(2, 0)
    err[:, 1] = torch.where(env.states[tools, -1, 0].bool(), err[:, 0], err[:, 1])
    forced = shown * (1 - 2 * err)
    rows = torch.arange(count)
    gap = 3 + tools % 2
    markers, actions = [], []
    ss = law.law.ss
    for length, order in zip(gap.tolist(), reverse.tolist(), strict=True):
        extra = draw(5, 18 - 3 * (length + 1))
        slack = torch.bincount(extra, minlength=5).tolist()
        marker, at = ss.layout(length, order, int(draw(3, 1).item()), slack)
        markers.append(marker)
        actions.append(at)
    start = torch.tensor(markers)
    value = start + gap[:, None]
    x = 0.13 * noise(8, 1, 8)[tools] + 0.23 * noise(count, 20, 8)
    x[rows, start[:, 0], 0] += 1.8
    x[rows, start[:, 1], 1] += 1.8
    x[rows, start[:, 2], :2] -= 1.2
    x[rows[:, None], value[:, :2], 2] += scale[:, None] * signs
    x[rows, value[:, 2], 2] += (2 * draw(2, count // 2) - 1).repeat_interleave(2)
    x[rows[:, None], value, 3] += 1.5
    x[rows, torch.tensor(actions), 4 + edit] += 1.9
    near = x.clone()
    near[rows[:, None], value - 2] = x[rows[:, None], value]
    near[rows[:, None], value] = x[rows[:, None], value - 2]
    long = Scene(x, tools, forced, edit, reverse, gap, shown.double(), strength, err)
    return {"near": long._replace(x=near, gap=gap - 2), "far": long}


def fit_reader(train):
    view = {
        name: v._replace(forced=v.displayed)
        for name, v in zip(p.PANELS, train.values(), strict=True)
    }
    return p.maps(view)


def channel(shared):
    noise = (
        torch.tensor([12, 0, 0, 4] if shared else [9, 3, 3, 1], dtype=torch.double) / 16
    )
    labels = torch.arange(4)
    return noise[labels[:, None] ^ labels[None]]


def matrix(pi, table, independent=False):
    """Map display distributions to outcome distributions for all future probes."""
    k = 2 ** len(table)
    post = pi.unflatten(-1, (2, k))
    index = (
        (table > 0).long() * (2 ** torch.arange(len(table) - 1, -1, -1))[:, None]
    ).sum(0)
    static = torch.eye(k, dtype=torch.double)[index]
    out = pi.new_zeros(*pi.shape[:-1], 4, k)
    for g in (0, 1):
        transition = channel(g and not independent)[:, torch.arange(4) ^ (2 * g)]
        known = transition[:, :3] @ static
        state = post[..., g, :]
        out += (
            state.sum(-1)[..., None, None] * known
            + transition[:, 3:] * state[..., None, :]
        )
    return out


def relation(pi, table):
    if len(table) == 2:
        return pi
    return torch.cat([pi, table.expand(len(pi), -1), pi.new_zeros(len(pi), 1)], 1)


class Features(NamedTuple):
    logits: T
    r: T
    cue: T
    clean: T
    x: T


def features(net, x, c, read=None, folds=None):
    if read is None:
        read = law.g._read(
            x[:, :19].contiguous(), c["theta"].expand(len(x), -1), law.g._paths()
        )
        folds = c["table"].expand(len(x), -1, -1, -1)
    d = cw.probabilities(read.logits)
    f = law.mix(folds, read.hard_logits, d.new_zeros(len(x)))
    return (
        read.logits,
        torch.cat([d, f - d], 1),
        w.fit.cues(read),
        net.layer(x, 0)[:, -1],
    )


def write(d, theta, variant="normal"):
    if variant == "removed":
        return torch.zeros_like(d.x)
    if variant == "identity":
        return d.x
    if variant != "normal":
        raise ValueError(variant)
    return sp.slot(d.x, theta)


def layout(cue, z, key):
    at = POSITIONS[key]
    return torch.cat([cue[:, :at], z[:, None], cue[:, at:]], 1)


def logits(d, theta, extra):
    w1, w2, bias = theta[32:].split((16, 16, 2))
    return d.logits + d.r @ w1.view(8, 2) + extra @ w2.view(8, 2) + bias


def predict(net, d, theta, key, variant="normal"):
    z = write(d, theta, variant)
    if key in POSITIONS:
        first = layout(d.cue, z, key)
        extra = net.layer(torch.cat([first, d.r[:, None]], 1), 0)[:, -1] - d.r
    elif key == "sum":
        extra = (z + d.r).tanh()
    elif key == "gate":
        extra = z.tanh() * d.r
    elif key == "output":
        extra = z * d.clean
    else:
        raise ValueError(key)
    return logits(d, theta, extra)


def levels(bits):
    if bits not in BITS:
        raise ValueError("Unsupported code width")
    return 1 << (bits // 2)


def encode(margins, bits):
    n = levels(bits)
    a, b = torch.floor(margins.clamp(0, 1) * (n - 1) + 0.5).long().unbind(-1)
    return (n * a + b).to(torch.uint8)


def pair(code, bits):
    n = levels(bits)
    t = code.long()
    return torch.stack([t // n, t % n], -1).double() / (n - 1)


def masses(ab):
    a, b = ab.unbind(-1)
    return torch.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1)


def outcomes(d, table):
    return (d[:, None, :, None] * table).sum(2)


class Fit(NamedTuple):
    d: Features
    observed: T
    shown: T
    label: T


def collect(net, env, train, c, oof=None, folds=None):
    chunks = {"single": [], "joint": []}
    for idx, v in enumerate(train.values()):
        cut = slice(idx * len(v.x), (idx + 1) * len(v.x))
        extra = [] if oof is None else [type(oof)(*(t[cut] for t in oof)), folds[cut]]
        raw = features(net, v.x, c, *extra)
        for modes in p.REQUESTS:
            table = p.first(modes)
            kind = "single" if len(modes) == 1 else "joint"
            label = p.target(env, v, modes)
            for rho in (0, 1):
                log, replies = p.observe(env, modes, rho)
                pi, _ = p.filter_log(log)
                cols = torch.cat(
                    [
                        torch.zeros_like(replies[:, :1]),
                        2 * torch.arange(replies.size(1)) + 1 + replies,
                    ],
                    1,
                )
                actual = matrix(pi[torch.arange(len(pi))[:, None], cols], table)
                x = relation(pi[:, 0], table)
                chunks[kind].append(
                    (*raw, x[v.tools], actual[v.tools], v.displayed, label)
                )
    result = {}
    for key, rows in chunks.items():
        *inputs, obs, y, label = (torch.cat(items) for items in zip(*rows, strict=True))
        result[key] = Fit(Features(*inputs), obs, y, label)
    return result


def loss(ab, batch):
    prob = outcomes(masses(ab), batch.observed)
    idx = batch.label[:, None, None].expand(-1, prob.size(1), 1)
    return -prob.gather(2, idx).clamp_min(1e-30).log().mean()


@torch.enable_grad()
def learn(net, batch, key):
    prior = p.ch.prior(2)
    theta = prior.clone().requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.02, foreach=False)
    for _ in range(24):
        opt.zero_grad(set_to_none=True)
        y = predict(net, batch.d, theta, key)
        score = (
            loss(y.sigmoid(), batch)
            + 0.25 * torch.nn.functional.softplus(-batch.shown * y).mean()
        )
        obj = score + 0.001 * (theta - prior).square().sum()
        obj.backward()
        opt.step()
    return theta.detach()


def calibrate(batch, y, bits):
    base = batch.d.logits.sigmoid()
    losses = torch.stack(
        [
            loss(pair(encode(torch.lerp(base, y.sigmoid(), i / 8), bits), bits), batch)
            for i in range(9)
        ]
    )
    return losses.argmin().double() / 8, losses


@torch.no_grad()
def trial(seed):
    net = w.fit.network(seed)
    env = p.world(seed, 0)
    train = scenes(seed, 0, env)
    oof, folds, c = fit_reader(train)
    fit = collect(net, env, train, c, oof, folds)
    other = seed + 10000000
    otherenv = p.world(other, 0)
    panel = collect(net, otherenv, scenes(other, 0, otherenv), c)
    for kind, batch in fit.items():
        check = panel[kind]
        for key in HEADS:
            tag = kind + key
            theta = c[tag] = learn(net, batch, key)
            y = predict(net, check.d, theta, key)
            for bits in BITS:
                name = tag + str(bits)
                c[name + "Alpha"], c[name + "Loss"] = calibrate(check, y, bits)
    require(all(x.isfinite().all() for x in c.values()), "Nonfinite coefficients")
    return {k: v.tolist() for k, v in c.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: trial(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )

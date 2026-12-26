"""PELORUS. A joint posterior over relation changes and sensor drift."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_chock as ch
import torch
from rtm_repair_memodaydory_chock import cache, cw, law, sp, w

SEEDS = range(1571101, 1571106)
HEADS = ("internal", "sum", "productGate", "output", "empty")
PANELS = ("shortIndependent", "longIndependent")
REQUESTS = ((0,), (1,), (0, 1))


class Log(NamedTuple):
    s: torch.Tensor
    c: torch.Tensor
    rho: int


class World(NamedTuple):
    states: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    w: torch.Tensor


class Sample(NamedTuple):
    base: torch.Tensor
    x: torch.Tensor
    read: torch.Tensor
    cue: torch.Tensor
    clean: torch.Tensor
    tail: torch.Tensor
    state: torch.Tensor

    @property
    def memory(self):
        return cache.Cache(self.tail, self.state)


def world(seed, split):
    rng = torch.Generator().manual_seed(seed * 1000 + 870 + split)

    def draw(n, *size):
        return (torch.randint(n, size, generator=rng) == 0).long()

    start = draw(2, 8, 1, 3)
    states = torch.cat([start, draw(8, 8, 3, 3)], 1).cumsum(1) % 2
    return World(states, draw(4, 8, 4, 2), draw(4, 8, 4, 2), draw(4, 8))


def observe(env, modes, rho):
    if modes not in REQUESTS or rho not in (0, 1):
        raise ValueError("Expected one registered request")
    g = env.states[:, :, :1]
    r = env.states[:, :, 1:][:, :, list(modes)]
    u = env.u[:, :, list(modes)]
    v = u if rho else env.v[:, :, list(modes)]
    c = g ^ v
    return Log(g ^ r ^ u, c[:, :3].clone(), rho), torch.cat(
        (c[:, 3], g[:, 3] ^ env.w[:, None]), 1
    )


def first(modes):
    return torch.tensor(
        [ch.relation(cw.record((cw.br.XOR, cw.br.A)[i], 0, i)[0]) for i in modes]
    )


def target(env, v, modes):
    a = env.states[v.tools, -1]
    setting = cw.setting(v.forced) ^ (a[:, 0] * 2)
    # The evaluator uses the generating tables, independent of inference.
    known = torch.tensor([[0, 1, 1], [0, 0, 1]])[list(modes)]
    table = torch.cat([known.expand(len(a), -1, -1), a[:, 1:][:, list(modes), None]], 2)
    y = table[torch.arange(len(a)), :, setting]
    return (y * (2 ** torch.arange(len(modes) - 1, -1, -1))).sum(1)


def filter_log(log, rate=1 / 8, recent=False):
    """States are binary numbers G,R or G,R0,R1. Columns are stop,C0=0,C0=1,...,D=1."""
    s, c, rho = log
    n, t, m = s.shape
    if t != 4 or c.shape != (n, 3, m) or m not in (1, 2):
        raise ValueError("Four timestamps and three previous references required")
    bits = (torch.arange(2 ** (m + 1))[:, None] >> torch.arange(m, -1, -1)) & 1
    g, r = bits[:, :1], bits[:, 1:]
    transition = (
        (1 - rate) + (2 * rate - 1) * (bits[:, None] ^ bits[None]).double()
    ).prod(2)
    p = torch.full((n, len(g)), 1 / len(g), dtype=torch.double)
    for i in range(3 if recent else 0, 4):
        if i and not recent:
            p = p @ transition
        u = s[:, i, None] ^ g ^ r
        like = 0.75 - 0.5 * u.double()
        if i < 3:
            v = c[:, i, None] ^ g
            like *= rho * (u == v).double() + (1 - rho) * (0.75 - 0.5 * v.double())
        p = p * like.prod(-1)
        p = p / p.sum(-1, keepdim=True)
    d = 0.25 + 0.5 * g.double()
    one = torch.cat(
        [rho * (u ^ g).double() + (1 - rho) * d, d.expand(n, -1, -1)], 2
    ).transpose(1, 2)
    branch = torch.stack([1 - one, one], 2).flatten(1, 2)
    mass = torch.cat([p[:, None], p[:, None] * branch], 1)
    prob = mass.sum(2)
    return mass / prob[:, :, None], prob


def split_posterior(pi):
    p = pi.unflatten(-1, (2, -1))
    return (p.sum(-1, keepdim=True) * p.sum(-2, keepdim=True)).flatten(-2)


def collapse(q, pi, table):
    """Sum over G. Use only the G marginal for settings other than 11."""
    k = 2 ** len(table)
    p = pi.view(len(q), 2, k)
    a = torch.stack([q, q[:, [2, 3, 0, 1]]], 1)
    static = (a[:, :, :3] * p.sum(2, keepdim=True)).sum(1)
    index = (
        (table > 0).long() * (2 ** torch.arange(len(table) - 1, -1, -1))[:, None]
    ).sum(0)
    return ch.project(static, index.expand(len(q), -1), k) + (a[:, :, 3:] * p).sum(1)


def inputs(net, x, c, oof=None, folds=None):
    if oof is None:
        oof = law.g._read(
            x[:, :19].contiguous(), c["theta"].expand(len(x), -1), law.g._paths()
        )
        folds = c["table"].expand(len(x), -1, -1, -1)
    wt = x.new_zeros(len(x))
    hard = oof.hard_logits
    return ch.Input(
        w.fit.cues(oof),
        cw.probabilities(oof.logits),
        law.mix(folds, hard, wt),
        w.channel(hard, wt),
        net.layer(x, 0)[:, -1],
    )


def design(e, mem, rows, pi, table):
    q = e.p[rows]
    base = collapse(q, pi, table)
    x = pi
    if len(table) == 1:
        x = torch.cat([pi, table.expand(len(pi), -1), pi.new_zeros(len(pi), 1)], 1)
    read = torch.cat([q, e.bins[rows] - q], 1)
    return Sample(
        base, x, read, e.cue[rows], e.clean[rows], mem.tail[rows], mem.state[rows]
    )


def write(d, theta, key):
    if key == "removed":
        return torch.zeros_like(d.x)
    x = d.x
    if key == "reversed":
        size = 2 * d.base.size(1)
        x = torch.cat([x[:, :size].roll(size // 2, 1), x[:, size:]], 1)
    return sp.slot(x, theta)


def predict(net, d, theta, key):
    z = write(d, theta, key)
    r = d.read
    if key == "sum":
        extra = (z + r).tanh()
    elif key == "productGate":
        extra = z.tanh() * r
    elif key == "output":
        extra = z * d.clean
    elif key in ("internal", "empty", "removed", "reversed"):
        mem = d.memory
        if key == "empty":
            mem = cache.Cache(*(torch.zeros_like(x) for x in mem))
        extra = sp.differentiable(net, ch.advance(net, mem, z), r) - r
    else:
        raise ValueError(key)
    return ch.response(d.base, r, extra, theta)


def maps(scenes):
    """Double exclusion for only the two independent input conditions."""
    x = torch.cat([scenes[k].x for k in PANELS])[:, :19].contiguous()
    y = torch.cat([scenes[k].forced for k in PANELS])
    group = torch.cat([scenes[k].tools for k in PANELS])
    keep, idx = law.law.folds(group)
    paths = law.g._paths()
    with torch.enable_grad():
        theta = torch.cat(
            [law.g._train(x, y, mask, paths[-1]) for mask in keep.split(8)]
        )
    oof = law.g._read(x, theta[idx[-1, group]], paths)
    tables = []
    family = torch.zeros_like(group)
    for i in range(len(idx) - 1):
        rows = group != i
        held = law.g._read(x[rows], theta[idx[i, group[rows]]], paths)
        tables.append(law.table(held.hard_logits, y[rows], family[rows]))
    return (
        oof,
        torch.stack(tables)[group],
        {"theta": theta[0], "table": law.table(oof.hard_logits, y, family)},
    )


def gather(net, seed, scenes, c, oof=None, folds=None):
    env = world(seed, 0)
    chunks = {kind: [] for kind in ch.KINDS}
    for name in PANELS:
        v = scenes[name]
        start = PANELS.index(name) * len(v.x)
        cut = slice(start, start + len(v.x))
        extra = (
            [] if oof is None else [type(oof)(*(item[cut] for item in oof)), folds[cut]]
        )
        e = inputs(net, v.x, c, *extra)
        mem = w.fit.ff.stream(net, e.cue)
        for modes in REQUESTS:
            kind = "single" if len(modes) == 1 else "joint"
            y = target(env, v, modes)
            for rho in (0, 1):
                log, replies = observe(env, modes, rho)
                pi, _ = filter_log(log)
                pick = torch.cat(
                    [
                        torch.zeros_like(replies[:, :1]),
                        2 * torch.arange(replies.size(1)) + 1 + replies,
                    ],
                    1,
                )
                observed = pi[torch.arange(len(pi))[:, None], pick]
                rows = torch.arange(len(y)).repeat_interleave(pick.size(1))
                d = design(e, mem, rows, observed[v.tools].flatten(0, 1), first(modes))
                chunks[kind].append((*d, y[rows, None]))
    out = {}
    for k, items in chunks.items():
        *features, label = [torch.cat(xs) for xs in zip(*items, strict=True)]
        out[k] = Sample(*features), label
    return out


@torch.enable_grad()
def train(net, d, target, key):
    init = ch.prior(d.base.size(1))
    theta = init.clone().requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.02, foreach=False)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        obj = (
            ch.loss(predict(net, d, theta, key), target)
            + 0.001 * (theta - init).square().sum()
        )
        obj.backward()
        opt.step()
    return theta.detach()


@torch.no_grad()
def trial(seed):
    net = w.fit.network(seed)
    scenes = law.scene(seed, 0, ordinary=True)
    oof, folds, c = maps(scenes)
    fit = gather(net, seed, scenes, c, oof, folds)
    other = seed + 10000000
    panel = gather(net, other, law.scene(other, 0, ordinary=True), c)
    for kind in ch.KINDS:
        d, y = fit[kind]
        a, b = panel[kind]
        for key in HEADS:
            name = kind + key
            theta = c[name] = train(net, d, y, key)
            pred = predict(net, a, theta, key)
            c[name + "Alpha"], c[name + "Losses"] = ch.calibrate(a.base, pred, b)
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

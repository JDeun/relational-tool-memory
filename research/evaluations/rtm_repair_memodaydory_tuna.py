"""TUNA. Choose paid checks from a Dory hidden read with on-policy feedback."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_bream as b
import rtm_repair_memodaydory_perch as p
import torch
from torch.nn import functional as F

DT = b.DT
R = 13 / 16
COST = 1 / 4
TRAIN = (1 / 32, 3 / 8)
SETS = {"mixed": TRAIN, "middle": (3 / 16,), "fast": (13 / 32,)}
SEEDS = range(1924101, 1924105)


class World:
    def __init__(self, seed, n, length, rates, r=R):
        rng = torch.Generator().manual_seed(seed)

        def rnd(t):
            return torch.rand((n, t), generator=rng, dtype=DT)

        def sign(t):
            return 2 * t.to(DT) - 1

        h = torch.tensor(rates, dtype=DT)[
            torch.randint(len(rates), (n,), generator=rng)
        ]
        self.n = n
        self.length = length
        self._y = sign(rnd(1) < 0.5) * sign(rnd(length) >= h[:, None]).cumprod(1)
        self._z = self._y * sign(rnd(length) < (1 + r) / 2)
        self._cal = self._y[:, 0] * sign(rnd(1)[:, 0] < (1 + r) / 2)
        self._mask = rnd(length) < 0.5
        self._mask[:, 0] = True

    def explore(self):
        return torch.where(self._mask, self._z, 0.0)

    def buy(self, i, mask):
        return torch.where(mask, self._z[:, i], 0.0)

    def estimate(self):
        return float((self._cal * self._z[:, 0]).mean().clamp(0.01, 0.98).sqrt())

    def grade(self, runs, cost):
        return metrics(runs, self._y, cost)


def estimate(world):
    z = world.explore()
    k = world.estimate()
    v = torch.nn.Parameter(torch.tensor([-2.0, 0.5], dtype=DT))
    opt = torch.optim.Adam([v], lr=0.075)
    for _ in range(112):
        opt.zero_grad(set_to_none=True)
        loss = p.likelihood(z, 0.499 * v.sigmoid(), k)
        loss.backward()
        opt.step()
    return (
        (0.499 * v.detach().sigmoid()).sort().values,
        k,
        len(z) + int(z.count_nonzero()),
    )


class Native(NamedTuple):
    h1: torch.Tensor
    q: torch.Tensor
    gate: torch.Tensor
    state: torch.Tensor

    def at(self, ix):
        return Native(*(v[ix] for v in self))


@torch.no_grad()
def ordinary(stack, seed, n, length, lo):
    """Separate independent token stream. Each position can use only its own cache."""
    rng = torch.Generator().manual_seed(seed)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    tokens = 4 + torch.randint(8, (length, n), generator=rng)
    prefix = lo + torch.randint(4, (n,), generator=rng)
    low, mid, high = b.prefix(stack, b.Reports(prefix, None, None))
    frames = []
    for ids in tokens:
        low, h1 = b.native(stack.nets[0], 0, low, embed[ids])
        stage = b.advance(stack.nets[1], mid, h1)
        mid = stage.cache
        frames.append(Native(h1, stage.q, stage.gate, mid.state))
        h3 = b.g.post(stack.nets[1], 2, h1, stage.gate, b.raw(stage, mid), Counter())
        high, _ = b.native(stack.nets[2], 4, high, h3)
    return Native(*(torch.stack(v, 0) for v in zip(*frames, strict=True)))


def statistics(w, s, a, last):
    m = s.sum(1)
    n = (a * s).sum(1)
    c = (a * w).sum(1)
    return torch.stack(
        (
            m,
            n,
            c,
            m.abs(),
            n.abs(),
            torch.full_like(m, float(last)),
            torch.ones_like(m),
        ),
        1,
    )


def advantage(x, k, cost):
    m, n, c, am, an, last, _ = x.T
    edge = k - 2 * cost
    now = (k - am).clamp_min(0) - 2 * cost
    later = 0.5 * sum(
        torch.maximum((n + z * c).abs(), edge * (1 + z * m)) for z in (-k, k)
    ) - an.clamp_min(edge)
    return (now + (1 - last) * later) / 2


def update(w, s, a, observed, k):
    e = k * observed[:, None]
    tw, ts = w + e * s, s + e * w
    den = tw.sum(1, keepdim=True)
    return tw / den, a * ts / den, ts.sum(1) / den[:, 0]


def training(z, h, k):
    w = h.new_full((len(z), len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    rows = []
    for i, v in enumerate(z.T):
        rows.append(statistics(w, s, 1 - 2 * h, i == z.size(1) - 1))
        w, s, _ = update(w, s, 1 - 2 * h, v, k)
    return torch.cat(rows)


def read(net, hidden, x, fit, mode):
    mat, head = fit
    amp = x @ mat
    if mode == "output":
        return b.augmented(amp.tanh()) @ head
    if mode == "removed":
        amp = amp * 0
    if mode == "reverse":
        amp = -amp
    delta = (amp * hidden.gate.sign()).reshape(-1, 4, 2)
    q = hidden.q
    axis = F.normalize(q, dim=-1)
    if mode == "folded":
        raw = (q[..., None] * hidden.state).sum(2) + (axis * q).sum(
            2, keepdim=True
        ) * delta
    else:
        written = hidden.state + axis[..., None] * delta[:, :, None, :]
        raw = (q[..., None] * written).sum(2)
    h3 = b.g.post(net, 2, hidden.h1, hidden.gate, raw / math.sqrt(3), Counter())
    return b.augmented(h3) @ head


def learn(net, hidden, x, target, seed, mode, steps=128, rate=0.055):
    rng = torch.Generator().manual_seed(seed)

    def init(*shape):
        return (0.1 * torch.randn(shape, dtype=DT, generator=rng)).requires_grad_()

    fit = init(x.size(1), 8), init(9)
    opt = torch.optim.Adam(fit, lr=rate)
    for _ in range(steps):
        j = torch.randint(len(x), (384,), generator=rng)
        opt.zero_grad(set_to_none=True)
        y = read(net, hidden.at(j), x[j], fit, mode)
        loss = F.softplus(-target[j] * y).mean()
        loss.backward()
        opt.step()
    return tuple(t.detach() for t in fit)


class Result(NamedTuple):
    take: torch.Tensor
    scores: torch.Tensor
    regret: torch.Tensor
    logit: torch.Tensor
    disagree: torch.Tensor


@torch.no_grad()
def play(env, net, frames, h, k, cost, fit, mode):
    w = h.new_full((env.n, len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    rows = []
    a = 1 - 2 * h
    for i in range(env.length):
        x = statistics(w, s, a, i == env.length - 1)
        gap = advantage(x, k, cost)
        if mode == "teacher":
            y = gap
        elif mode == "greedy":
            y = (k - x[:, 3]) / 2 - cost
        elif mode == "always":
            y = torch.ones_like(gap)
        elif mode == "never":
            y = -torch.ones_like(gap)
        else:
            y = read(net, frames.at(i), x, fit, mode)
        ask = y > 1e-12
        v = env.buy(i, ask)
        w, s, score = update(w, s, a, v, k)
        disagree = ask != (gap > 1e-12)
        rows.append(Result(ask, score, disagree * gap.abs(), y, disagree))
    return Result(*(torch.stack(v, 1) for v in zip(*rows, strict=True)))


def metrics(runs, target, cost):
    main = runs["internal"]
    good = (main.scores >= 0) == (target > 0)
    out = {}
    for key, v in runs.items():
        hit = (v.scores >= 0) == (target > 0)
        net = hit.to(DT) - cost * v.take.to(DT)
        edge = (good.to(DT) - cost * main.take.to(DT) - net).sum(1)
        out[key] = {
            "hits": int(hit.sum()),
            "checks": int(v.take.sum()),
            "net": float(net.sum()),
            "fixed": int((good & ~hit).sum()),
            "lost": int((~good & hit).sum()),
            "changed": int((main.take != v.take).sum()),
            "sign_change": int((main.scores.sign() != v.scores.sign()).sum()),
            "teacher_errors": int(v.disagree.sum()),
            "local_regret": float(v.regret.sum()),
            "peak": float(edge.max()),
            "wins": int((edge > 0).sum()),
            "losses": int((edge < 0).sum()),
        }
    return {
        "metrics": out,
        "error": float((main.logit - runs["folded"].logit).abs().max()),
    }


def run(seed):
    h, k, calls = estimate(World(seed + 10, 384, 24, TRAIN))
    stack = b.t.make(seed)
    net = stack.nets[1]
    z = World(seed + 20, 192, 20, TRAIN).explore()
    frames = ordinary(stack, seed + 30, len(z), z.size(1), 16)
    feats = Native(*(a.flatten(0, 1) for a in frames))
    x = training(z, h, k)
    target = torch.where(advantage(x, k, COST) > 1e-12, 1.0, -1.0)
    fits = {
        mode: learn(net, feats, x, target, seed + 40, mode)
        for mode in ("internal", "output")
    }
    row = {
        "seed": seed,
        "training_calls": calls + int(z.count_nonzero()),
        "rates": h.tolist(),
        "k": k,
    }
    for j, (name, rates) in enumerate(SETS.items(), 1):
        env = World(seed + 100 * j, 128, 24, rates)
        obs = ordinary(stack, seed + 100 * j + 10, env.n, env.length, 24)
        results = {
            mode: play(
                env, net, obs, h, k, COST, fits.get(mode, fits["internal"]), mode
            )
            for mode in (
                "internal",
                "folded",
                "removed",
                "reverse",
                "output",
                "teacher",
                "greedy",
                "always",
                "never",
            )
        }
        row[name] = env.grade(results, COST)
    return row


def summarize(rows, name):
    cases = [r[name] for r in rows]
    result = {}
    for key in cases[0]["metrics"]:
        arms = [c["metrics"][key] for c in cases]
        out = {k: sum(x[k] for x in arms) for k in arms[0] if k != "peak"}
        diffs = [
            c["metrics"]["internal"]["net"] - c["metrics"][key]["net"] for c in cases
        ]
        out["leave_stream"] = sum(diffs) - max(x["peak"] for x in arms)
        out["leave_network"] = sum(diffs) - max(diffs)
        result[key] = out
    return {"metrics": result, "error": max(c["error"] for c in cases)}


if __name__ == "__main__":
    b.t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": {name: summarize(rows, name) for name in SETS}},
            sort_keys=True,
            allow_nan=False,
        )
    )

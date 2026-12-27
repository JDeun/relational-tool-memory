"""MULLET. Distil a two-step teacher on matched-budget, policy-selected observations."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_tuna as t
import torch
from torch.nn import functional as F

DT = t.DT
TRAIN = (1 / 24, 11 / 32)
TEST = {"mixed": TRAIN, "middle": (1 / 6,), "fast": (2 / 5,)}
R = 25 / 32
COST = 15 / 64
SEEDS = range(1934101, 1934105)


class Batch(NamedTuple):
    frame: t.Native
    clean: torch.Tensor
    x: torch.Tensor
    goal: torch.Tensor


def standard(net, frame):
    raw = (frame.q[..., None] * frame.state).sum(2) / (3**0.5)
    return t.b.g.post(net, 2, frame.h1, frame.gate, raw, Counter())


def batch(net, frames, z, h, k):
    frame = t.Native(*(a.flatten(0, 1) for a in frames))
    x = t.training(z, h, k)
    return Batch(
        frame,
        standard(net, frame),
        x,
        torch.where(t.advantage(x, k, COST) > 1e-12, 1.0, -1.0),
    )


def score(net, frame, clean, x, fit, mode, center):
    pred = t.read(net, frame, x, fit, mode)
    return pred - clean @ fit[1][:-1] if center else pred


def learn(net, data, seed, mode, center, start=None):
    g = torch.Generator().manual_seed(seed)

    def new(*shape):
        return 0.1 * torch.randn(shape, dtype=DT, generator=g)

    if start is None:
        start = (new(7, 8), new(9))
    fit = tuple(v.detach().clone().requires_grad_() for v in start)
    opt = torch.optim.Adam(fit, lr=0.055 if len(data) == 1 else 0.025)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        for block in data:
            j = torch.randint(len(block.goal), (384 // len(data),), generator=g)
            y = score(
                net, block.frame.at(j), block.clean[j], block.x[j], fit, mode, center
            )
            (F.softplus(-block.goal[j] * y).mean() / len(data)).backward()
        opt.step()
    return tuple(v.detach() for v in fit)


def controls(env, paid, seed):
    if not 0 <= paid <= env.n * env.length:
        raise ValueError("invalid budget")
    order = torch.randperm(
        env.n * env.length, generator=torch.Generator().manual_seed(seed)
    )
    mask = (order < paid).reshape(env.n, env.length)
    return torch.stack([env.buy(i, v) for i, v in enumerate(mask.T)], 1)


@torch.no_grad()
def rollout(net, frames, env, h, k, fit, mode, center):
    w = h.new_full((env.n, len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    action_log = []
    rows = []
    for i in range(env.length):
        frame = frames.at(i)
        x = t.statistics(w, s, 1 - 2 * h, i == env.length - 1)
        gap = t.advantage(x, k, COST)
        if mode == "teacher":
            y = gap
        elif mode == "greedy":
            y = (k - x[:, 3]) / 2 - COST
        else:
            clean = standard(net, frame)
            y = score(net, frame, clean, x, fit, mode, center)
        ask = y > 1e-12
        z = env.buy(i, ask)
        action_log.append(z)
        w, s, v = t.update(w, s, 1 - 2 * h, z, k)
        disagree = ask != (gap > 1e-12)
        rows.append(t.Result(ask, v, disagree * gap.abs(), y, disagree))
    return t.Result(*(torch.stack(q, 1) for q in zip(*rows, strict=True))), torch.stack(
        action_log, 1
    )


def train(stack, seed, h, k):
    net = stack.nets[1]

    def stream(offset):
        world = t.World(seed + offset, 128, 20, TRAIN, R)
        frames = t.ordinary(stack, seed + offset + 1, 128, 20, 16)
        return world, frames

    a, fa = stream(20)
    z = a.explore()
    first = batch(net, fa, z, h, k)
    arms = {
        "center": ("internal", True),
        "plain": ("internal", False),
        "output": ("output", False),
    }
    start = {
        name: learn(net, [first], seed + 30, mode, c)
        for name, (mode, c) in arms.items()
    }
    active, af = stream(40)
    _, history = rollout(net, af, active, h, k, start["center"], "internal", True)
    count = int(history.count_nonzero())
    random, rf = stream(50)
    matched = controls(random, count, seed + 52)
    if count != int(matched.count_nonzero()):
        raise ArithmeticError("budget")
    fits = {}
    for label, extra in [
        ("paid", batch(net, af, history, h, k)),
        ("random", batch(net, rf, matched, h, k)),
    ]:
        for name, (mode, c) in arms.items():
            fits[name + "_" + label] = (
                learn(net, [first, extra], seed + 60, mode, c, start[name]),
                mode,
                c,
            )
    return fits, int(z.count_nonzero()), count


def run(seed):
    stack = t.b.t.make(seed)
    net = stack.nets[1]
    h, k, calls = t.estimate(t.World(seed + 10, 384, 24, TRAIN, R))
    fits, first, extra = train(stack, seed, h, k)
    row = {
        "seed": seed,
        "fit_calls": calls,
        "first": first,
        "extra_each": extra,
        "k": k,
        "rates": h.tolist(),
    }
    candidate = fits.pop("center_paid")
    fits["internal"] = candidate
    for mode in ("folded", "removed", "reverse", "teacher", "greedy"):
        fits[mode] = (candidate[0], mode, True)
    for i, (key, rates) in enumerate(TEST.items(), 1):
        env = t.World(seed + 100 * i, 128, 24, rates, R)
        frames = t.ordinary(stack, seed + 100 * i + 10, 128, 24, 24)
        before = t.Native(*(v.clone() for v in frames))
        results = {
            name: rollout(net, frames, env, h, k, *config)[0]
            for name, config in fits.items()
        }
        if not all(torch.equal(x, y) for x, y in zip(before, frames, strict=True)):
            raise ArithmeticError("changed ordinary inputs")
        row[key] = env.grade(results, COST)
    return row


if __name__ == "__main__":
    t.b.t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": {key: t.summarize(rows, key) for key in TEST}},
            sort_keys=True,
            allow_nan=False,
        )
    )

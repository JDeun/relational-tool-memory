"""MARGAY. Condition the entire recurrent update on learned event relevance."""

import json
import sys
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path

import rtm_repair_memodaydory_titanium as t
import torch

g = t.g
DT = t.DT
SEEDS = tuple(range(1804201, 1804205))
SITES = (0, 2, 4)
CONFIGS = ((0,), (2,), (4,), SITES)
MODES = ("soft", "hard", "uniform", "reverse", "independent")


def key(sites, mode):
    return mode + "_" + "".join(map(str, sites))


def batch(kodkod, train=False, edit=False):
    counts = torch.tensor(kodkod["counts"], dtype=DT)
    if counts.shape != (16, 4) or bool((counts < 0).any()):
        raise ValueError("invalid table")
    inputs = []
    weights = []
    payload = []
    for i in range(16):
        row = counts[i ^ 8 if edit else i] + 1
        for xs in product((-1, 1), repeat=4):
            if prod(xs) != (-1 if train else 1):
                continue
            for start in range(7, 11) if train else range(15, 19):
                inputs.append(
                    [*(4 + int(x > 0) for x in xs), start, start + 1, start + 2, 6]
                )
                weights.append(row)
                payload.append(xs)
    raw = torch.stack(weights)
    return (
        torch.tensor(inputs),
        raw / raw.sum(-1, keepdim=True),
        torch.tensor(payload, dtype=DT),
    )


def controls(p, mode):
    if mode == "soft":
        first = p
    elif mode == "hard":
        first = torch.zeros_like(p).scatter(1, p.argmax(1, keepdim=True), 1)
    elif mode == "uniform":
        first = torch.full_like(p, 0.25)
    elif mode == "reverse":
        first = p.flip(1)
    elif mode == "independent":
        v = p.reshape(-1, 2, 2)
        first = (v.sum(1, keepdim=True) * v.sum(2, keepdim=True)).flatten(1)
    else:
        raise ValueError("unknown control")
    return torch.cat((first, torch.zeros_like(first)), 1)


def run(stack, ids, sites, rates):
    """All packed convolution inputs advance, even for a protected state."""
    if not set(sites).issubset(SITES) or rates.shape != ids.shape:
        raise ValueError("invalid retention schedule")
    if not bool(torch.isfinite(rates).all()) or rates.min() < 0 or rates.max() > 1:
        raise ValueError("invalid gain")
    states = [t.expand(prior, len(ids)) for prior in stack.prev]
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    saved = []
    for j, tokens in enumerate(ids.T):
        x = words[tokens]
        for i, (h, net) in enumerate(zip(SITES, stack.nets, strict=True)):
            prev = states[i]
            if h in sites:
                u, packed, d, b = g.cache._project(net, x)
                window = torch.cat((prev.tail, packed[:, None]), 1)
                v, k, q = g.cache._parts(net, window.transpose(1, 2))
                rate = rates[:, j, None]
                st = g.s.advance(prev.state, d * rate, b * rate, k, v)
                current = g.cache.Cache(window[:, 1:].clone(), st)
            else:
                current, u, q = g.project(net, prev, x, Counter())
            x = g.emit(net, h, x, u, q, current.state, Counter())
            states[i] = current
        saved.append(x)
    return torch.stack(saved, 1), tuple(states)


def output_features(h, p):
    return torch.cat((h, p, (p[:, :, None] * h[:, None, :]).flatten(1)), 1)


def fit(x, y):
    center = x.mean(0)
    design = x - center
    system = design.T @ design
    system.diagonal().add_(len(x) * 0.0001)
    w = torch.linalg.solve(system, design.T @ (y - y.mean()))
    return torch.cat((w, (y.mean() - center @ w).reshape(1))).tolist()


def predict(hidden, coef):
    w = torch.as_tensor(coef, dtype=hidden.dtype, device=hidden.device)
    return hidden @ w[:-1] + w[-1]


def encode(scores):
    if not bool(torch.isfinite(scores).all()):
        raise ArithmeticError("nonfinite prediction")
    return "".join("1" if k > 0 else "0" for k in scores.tolist())


def result(train, test, y):
    coef = fit(train, y)
    scores = predict(test, coef)
    return {"coef": coef, "codes": encode(scores)}


@torch.no_grad()
def evaluate(data):
    tr, x, targets = batch(data, train=True)
    te, z, signs = batch(data)
    y = (x * targets).sum(1)
    # Apply integer numerators for the direct decision including ties.
    votes = (torch.tensor(data["counts"]) + 1).repeat_interleave(len(te) // 16, 0)
    direct = encode((votes * signs.long()).sum(1))
    ids = torch.cat((tr, te))
    p = torch.cat((x, z))
    nets = {}
    for seed in SEEDS:
        stack = t.make(seed)
        out = {"direct": {"coef": [], "codes": direct}}
        normal = run(stack, ids, (), torch.ones_like(ids, dtype=DT))[0][:, -1]
        u, v = normal.split(len(tr))
        out["base"] = result(u, v, y)
        out["output"] = result(output_features(u, x), output_features(v, z), y)
        for mode in MODES:
            rates = controls(p, mode)
            for sites in CONFIGS:
                hidden = run(stack, ids, sites, rates)[0][:, -1]
                a, b = hidden.split(len(tr))
                out[key(sites, mode)] = result(a, b, y)
        nets[str(seed)] = out
    return {"nets": nets, "train": len(tr), "test": len(te)}


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )

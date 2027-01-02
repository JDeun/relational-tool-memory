"""LION. Train local signs, then write online into one value head at layer four."""

import json
import sys
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_margay as m
import torch
import torch.nn.functional as F

g = m.g
DT = m.DT
SOURCES = ("local", "skip")
MODES = ("soft", "uniform", "reverse")
SEEDS = tuple(range(1805201, 1805205))


class Inputs(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor
    payload: torch.Tensor

    def probs(self):
        return self.weights / self.weights.sum(-1, keepdim=True)


def batch(data, train=False, edit=False):
    rows, weights, labels = [], [], []
    for i, counts in enumerate(data["counts"]):
        if edit:
            counts = data["counts"][i ^ 8]
        for payload in product((-1, 1), repeat=4):
            if prod(payload) != (-1 if train else 1):
                continue
            for start in range(4, 8) if train else range(13, 17):
                rows.append(
                    [
                        *(22 + int(s > 0) for s in payload),
                        start,
                        start + 1,
                        start + 2,
                        24,
                    ]
                )
                weights.append([v + 1 for v in counts])
                labels.append(payload)
    return Inputs(
        torch.tensor(rows),
        torch.tensor(weights, dtype=DT),
        torch.tensor(labels, dtype=DT),
    )


def events(stack, ids):
    """Layer four cannot affect the earlier layers in this feed-forward prefix."""
    words = stack.ctx.net.w["model.embed_tokens.weight"][ids]
    x = torch.cat((stack.ctx.prefix.expand(len(ids), -1, -1), words), dim=1)
    for i in range(4):
        x = stack.ctx.net.layer(x, i)
    return {"skip": words, "local": x[:, -ids.shape[1] :]}


def weights(w, mode):
    if mode == "soft":
        return w
    if mode == "uniform":
        return torch.ones_like(w)
    if mode == "reverse":
        return w.flip(1)
    raise ValueError("unknown method")


def cumulative(w):
    if w.shape[-1] != 4 or not bool((w > 0).all()):
        raise ValueError("four strictly positive masses required")
    return w / w.cumsum(-1)


class Result(NamedTuple):
    hidden: torch.Tensor
    cache: object
    section: torch.Tensor
    query: torch.Tensor
    gate: torch.Tensor


def emit(net, x, u, q, current):
    hidden = g.emit(net, 4, x, u, q, current.state, Counter())
    gate = F.silu(net.linear(g.cache._MIX + "z_proj", u))
    return Result(hidden, current, x, q, gate)


def forward(stack, local, values=None, w=None):
    if (values is None) != (w is None):
        raise ValueError("incomplete intervention")
    r = cumulative(w) if w is not None else None
    net = stack.nets[-1]
    prev = m.t.expand(stack.prev[-1], len(local))
    if r is not None:
        st = prev.state.clone()
        st[:, 0] = 0
        prev = prev._replace(state=st)
    for j, x in enumerate(local.unbind(1)):
        u, packed, d, b = g.cache._project(net, x)
        window = torch.cat((prev.tail, packed[:, None]), 1)
        v, k, q = g.cache._parts(net, window.transpose(1, 2))
        if r is not None:
            d[:, 0] = 0
            gates = b.reshape(*v.shape[:-1])
            gates[:, :, 0] = 0
            if j < 4:
                gates[:, 0, 0] = r[:, j]
                k[:, 0, 0] = k.new_tensor([1.0, 0.0, 0.0])
                v[:, 0, 0, 0] = values[:, j]
                v[:, 0, 0, 1] = 0
            b = gates.flatten(1)
        state = g.s.advance(prev.state, d, b, k, v)
        prev = g.cache.Cache(window[:, 1:].clone(), state)
    return emit(net, x, u, q, prev)


def extract(net, result, rounded=False):
    # The output norm has a positive divisor shared by the first group.
    w = net.w[g.cache._MIX + "out_proj.weight"]
    e0 = w.new_zeros(w.shape[1])
    e0[0] = 1
    axis = torch.linalg.solve(w.T, e0)
    gain = net.w[g.cache._MIX + "norm.weight"][0]
    hidden = result.hidden
    if rounded:
        hidden = hidden.bfloat16().to(DT)
    projected = (hidden - result.section) @ axis
    orientation = result.query[:, 0, 0] * result.gate[:, 0] * gain
    return projected * orientation.sign()


def projected(x, coef):
    return m.predict(x[:, :4].reshape(-1, 8), coef).reshape(len(x), 4)


def direct_sum(w, values):
    return (w * values).sum(1) / w.sum(1)


def train_one(stack, tr, te):
    x = events(stack, tr.ids)
    z = events(stack, te.ids)
    y = (tr.probs() * tr.payload).sum(1)
    clean = forward(stack, x["local"])
    clean_test = forward(stack, z["local"])
    ans = {
        "direct": {"codes": m.encode((te.weights * te.payload).sum(1))},
        "base": m.result(clean.hidden, clean_test.hidden, y),
    }
    coefs = {}
    detail = {}
    for src in SOURCES:
        coef = m.fit(x[src][:, :4].reshape(-1, 8), tr.payload.flatten())
        coefs[src] = coef
        local = projected(x[src], coef)
        hold = projected(z[src], coef)
        for mode in MODES:
            group = src + "_" + mode
            first = forward(stack, x["local"], local, weights(tr.weights, mode))
            w = weights(te.weights, mode)
            result = forward(stack, z["local"], hold, w)
            ans[group + "_hidden"] = m.result(first.hidden, result.hidden, y)
            slot = result.cache.state[:, 0, 0, 0]
            reference = direct_sum(w, hold)
            paths = {
                "slot": slot,
                "sum": reference,
                "fp64": extract(stack.nets[-1], result),
                "bf16": extract(stack.nets[-1], result, True),
            }
            for name, scores in paths.items():
                ans[group + "_" + name] = {"codes": m.encode(scores)}
            detail[group] = {
                "max_abs": float((slot - reference).abs().max()),
                "near_zero": int((reference.abs() < 1e-10).sum()),
                "changes": {
                    name: int(((scores > 0) != (slot > 0)).sum())
                    for name, scores in paths.items()
                },
            }
    return ans, coefs, detail


@torch.no_grad()
def evaluate(data):
    tr = batch(data, train=True)
    te = batch(data)
    nets, coefs, detail = {}, {}, {}
    for seed in SEEDS:
        s = str(seed)
        nets[s], coefs[s], detail[s] = train_one(m.t.make(seed), tr, te)
    return {"nets": nets, "coefs": coefs, "detail": detail}


if __name__ == "__main__":
    m.t.setup()
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

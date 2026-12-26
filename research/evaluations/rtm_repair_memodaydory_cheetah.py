"""CHEETAH. Encode a strict margin and check final output rounding selectively."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_lion as l
import torch

DT = l.DT
g = l.g
EPS = 1e-10
SEEDS = tuple(range(1806201, 1806205))


def batch(data):
    rows = []
    w = []
    for counts in data["counts"]:
        for xs in product((25, 26), repeat=4):
            for start in range(7, 11):
                rows.append([*xs, start, start + 1, start + 2, 27])
                w.append([1 + c for c in counts])
    return torch.tensor(rows), torch.tensor(w, dtype=DT)


def write(stack, x, values, w, margin):
    net = stack.nets[-1]
    prev = l.m.t.expand(stack.prev[-1], len(x))
    state = prev.state.clone()
    state[:, 0] = 0
    if margin:
        state[:, 0, 0, 0] = -0.5
    gains = w / (int(margin) + w.cumsum(1))
    tail = prev.tail
    for i, item in enumerate(x.unbind(1)):
        u, packed, d, b = g.cache._project(net, item)
        history = torch.cat((tail, packed[:, None]), 1)
        v, k, q = g.cache._parts(net, history.transpose(1, 2))
        tail = history[:, 1:].clone()
        d[:, 0] = 0
        beta = b.reshape(*v.shape[:-1])
        beta[:, :, 0] = 0
        if i < 4:
            beta[:, 0, 0] = gains[:, i]
            k[:, 0, 0] = k.new_tensor([1.0, 0.0, 0.0])
            v[:, 0, 0, 0] = values[:, i]
            v[:, 0, 0, 1] = 0
        state = g.s.advance(state, d, beta.flatten(1), k, v)
    return l.emit(net, item, u, q, g.cache.Cache(tail, state))


def enclosure(y, axis):
    """Conservative radius for a rounded linear functional."""
    z = y.bfloat16().abs()
    above = torch.nextafter(z, torch.full_like(z, torch.inf)).double()
    below = torch.nextafter(z, torch.zeros_like(z)).double()
    bad = (~torch.isfinite(above) | (z < torch.finfo(z.dtype).tiny)).any(-1)
    width = torch.maximum(above - z.double(), z.double() - below) * 0.5
    return width @ axis.abs(), bad


def split(net, result):
    w = net.w[g.cache._MIX + "out_proj.weight"]
    e = w.new_zeros(8)
    e[0] = 1
    axis = torch.linalg.solve(w.T, e)
    gain = net.w[g.cache._MIX + "norm.weight"][0]
    direction = (gain * result.gate[:, 0] * result.query[:, 0, 0]).sign()
    precise = (result.hidden - result.section) @ axis
    rounded = result.hidden.bfloat16().double()
    low = (rounded - result.section) @ axis
    radius, bad = enclosure(rounded, axis)
    flag = bad | (direction == 0) | (low.abs() <= radius + EPS)
    q = g.s.unit(result.query).repeat_interleave(2, 1)
    raw, _ = g.o.read(result.cache.state, q, None, "clean")
    ref = (
        net.norm((result.gate * raw.flatten(1)).reshape(len(raw), 2, 4))[:, 0, 0] * gain
    )
    error = float((precise - ref).abs().max())
    if not error <= EPS or not bool(((low - ref).abs() <= radius + EPS).all()):
        raise ArithmeticError("bound failed")
    return precise * direction, low * direction, flag, error


def code(x):
    return l.m.encode(x.long())


@torch.no_grad()
def evaluate(data):
    ids, w = batch(data)
    nets, readers = {}, {}
    for seed in SEEDS:
        stack = l.m.t.make(seed)
        basis = stack.ctx.net.w["model.embed_tokens.weight"][25:27]
        coef = l.m.fit(basis, basis.new_tensor([-1.0, 1.0]))
        pair = l.m.predict(basis, coef) > 0
        values = 2 * pair[ids[:, :4] - 25].double() - 1
        errors = int((pair != torch.tensor([False, True])).sum())
        readers[str(seed)] = {"coef": coef, "errors": errors}
        local = l.events(stack, ids)["local"]
        total = (values * w).sum(1)
        methods = {}
        for name, margin in (("plain", False), ("margin", True)):
            result = write(stack, local, values, w, margin)
            slot = result.cache.state[:, 0, 0, 0]
            exact = (total - int(margin) * 0.5) / (w.sum(1) + int(margin))
            precise, low, flag, error = split(stack.nets[-1], result)
            methods[name] = {
                "slot": code(slot > 0),
                "direct": code(total > 0),
                "fp64": code(precise > 0),
                "bf16": code(low > 0),
                "flags": code(flag),
                "checked": code(torch.where(flag, slot, low) > 0),
                "projection_error": error,
                "slot_error": float((slot - exact).abs().max()),
                "min_gap": float(slot.abs().min()),
            }
        nets[str(seed)] = methods
    return {"nets": nets, "readers": readers}


if __name__ == "__main__":
    l.m.t.setup()
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

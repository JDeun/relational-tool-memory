"""HORNBILL. Reuse one Dory head column to condition a learned read on past outcomes."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_owl as b
import torch
from torch.nn import functional as F

a, t, g, DT = b.a, b.t, b.g, b.DT
T = 16
SOURCES = ("input", "middle", "query")
SEEDS = range(1875101, 1875107)


def draw(seed, theta, n, base, length=T):
    rng = torch.Generator().manual_seed(seed)

    def r(w, *rest):
        return torch.randint(w, (n, *rest), generator=rng)

    hidden = r(2, length + 1)
    strong = hidden[:, 1:] ^ (r(8, length) == 0).long()
    weak = r(2, length)
    left = theta * (2 * hidden[:, :-1] - 1) > 0
    pair = 2 * torch.where(left, strong, weak) + torch.where(left, weak, strong)
    return b.History(
        torch.cat((base + r(4, 1), 4 + hidden[:, 0:1], 12 + pair), 1),
        2 * hidden[:, 1:].to(DT) - 1,
    )


class Row(NamedTuple):
    x: torch.Tensor
    mid: torch.Tensor
    origin: torch.Tensor
    state: torch.Tensor
    gate: torch.Tensor
    plain: torch.Tensor


class Tape(NamedTuple):
    rows: list
    saved: tuple


def capture(stack, words, overwrite=None):
    prev = a.roll(stack, a.initial(stack, len(words)), words[:, :2])
    rows = []
    for j, token in enumerate(words[:, 2:].T):
        x = stack.ctx.net.w["model.embed_tokens.weight"][token]
        lo, mid = a.step(stack.nets[0], 0, prev[0], x)
        net = stack.nets[1]
        cur, u, r = g.project(net, prev[1], mid, Counter())
        if overwrite is not None:
            cur = cur._replace(state=patch(cur.state, overwrite[:, j]))
        h3 = g.emit(net, 2, mid, u, r, cur.state, Counter())
        hi, h4 = a.step(stack.nets[2], 4, prev[2], h3)
        gate = F.silu(net.linear(g.cache._MIX + "z_proj", u))
        origin = g.s.unit(r).repeat_interleave(2, dim=1)
        rows.append(Row(x, mid, origin, cur.state, gate, h4))
        prev = (lo, cur, hi)
    return Tape(rows, prev)


def patch(state, m):
    out = state.clone()
    out[:, 0, :, 0] = torch.stack([torch.ones_like(m), m, torch.zeros_like(m)], 1)
    return out


def feature(row, key):
    if key == "input":
        return row.x
    if key == "middle":
        return row.mid
    if key == "query":
        return row.origin[:, ::2].flatten(1)
    if key == "plain":
        return row.plain
    raise ValueError("unknown feature")


def design(rows, key):
    return torch.stack([feature(z, key) for z in rows], 1).flatten(0, 1)


def train(stack, data):
    rows = capture(stack, data.words).rows
    prev = b.prior_labels(data).reshape(-1, 1)
    y = (data.truth.flatten() + 1) / 2
    out = {"plain": a.ridge(design(rows, "plain"), y), "theta": b.learn_theta(data)}
    for key in SOURCES:
        x = design(rows, key)
        coef = a.ridge(torch.cat((x, x * prev), 1), y)
        out[key] = coef.reshape(2, -1).T
    return out


def physical(net, state, origin, gate, code, m):
    # Perform the full grouped norm. Its denominator is positive for all inputs.
    if (gate[:, 0] == 0).any():
        raise ArithmeticError("zero gate")
    q = origin.clone()
    q[:, 0] = g.s.unit(torch.cat((code, torch.ones_like(code[:, :1])), 1))
    raw = (patch(state, m) * q[..., None]).sum(-2) / math.sqrt(3)
    grouped = (raw.flatten(1) * gate).reshape(len(m), 2, 4)
    return net.norm(grouped)[:, 0, 0] * gate[:, 0].sign()


def reduced(code, m):
    return code[:, 0] + code[:, 1] * m


def compute(net, row, weight, source, m, mode="internal"):
    z = feature(row, source) @ weight
    if mode == "direct":
        return reduced(z, m)
    sign = {"internal": 1, "remove": 0, "reverse": -1}[mode]
    return physical(net, row.state, row.origin, row.gate, z, sign * m)


def replay(stack, rows, words, weight, source, mode="internal", edits=None):
    m = b.start(words)
    scores = []
    for i, row in enumerate(rows):
        score = compute(stack.nets[1], row, weight, source, m, mode)
        if edits is not None:
            score = score * edits[:, i]
        m = b.choose(score)
        scores.append(score)
    return torch.stack(scores, 1)


def trusted(theta, words):
    m = b.start(words)
    out = []
    for pair in b.reports(words).unbind(1):
        m = a.follow(pair, theta * m)
        out.append(m)
    return torch.stack(out, 1)


def diff(left, right):
    return {
        str(j): {
            k: float((x - y).abs().max())
            for k, x, y in zip(("tail", "matrix"), l, r, strict=True)
        }
        for j, l, r in zip(a.SITES, left, right, strict=True)
    }


def predict(stack, weights, words):
    tape = capture(stack, words)
    result = {
        "bit": trusted(weights["theta"], words),
        "plain": (design(tape.rows, "plain") @ weights["plain"]).reshape(
            len(words), -1
        ),
    }
    for key in SOURCES:
        for mode in ("internal", "direct", "remove", "reverse"):
            result[key + "_" + mode] = replay(
                stack, tape.rows, words, weights[key], key, mode
            )
    result["write"] = result["input_internal"]
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("invalid")
    old = torch.cat((b.start(words)[:, None], b.choose(result["write"])[:, :-1]), 1)
    damaged = capture(stack, words, old)
    seq = torch.cat(
        (
            stack.ctx.prefix.expand(len(words), -1, -1),
            stack.ctx.net.w["model.embed_tokens.weight"][words],
        ),
        1,
    )
    ref, _ = g.o.reference(stack.ctx, stack.nets[-1], seq)
    return result, g.cache_error(tape.saved, ref), diff(tape.saved, damaged.saved)


def run(seed):
    theta = 1 if seed % 2 == 0 else -1
    stack = t.make(seed)
    fit = train(stack, draw(seed + 20, theta, 192, 16))
    test = draw(seed + 40, theta, 256, 24)
    pred, gap, stale = predict(stack, fit, test.words)
    mismatch = {
        key: int(
            (b.choose(pred[key + "_internal"]) != b.choose(pred[key + "_direct"])).sum()
        )
        for key in SOURCES
    }
    return {
        "theta": theta,
        "seed": seed,
        "estimated": fit["theta"],
        "stale": stale,
        "cache_error": gap,
        "expanded_error": max(mismatch.values()),
        "mismatch": mismatch,
        **b.metrics(pred, test),
    }


def summary(rows):
    s = b.summary(rows)
    del s["expanded_error"]
    s["mismatch"] = {k: sum(row["mismatch"][k] for row in rows) for k in SOURCES}
    s["stale"] = {
        j: {k: max(r["stale"][j][k] for r in rows) for k in ("tail", "matrix")}
        for j in ("0", "2", "4")
    }
    return s


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summary(rows)}, sort_keys=True, allow_nan=False
        )
    )

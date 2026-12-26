"""WAGTAIL. Constrain a terminal classifier on two forced channel encodings."""

import json
from collections import Counter
from fractions import Fraction as Q

import rtm_repair_memodaydory_kittiwake as k
import torch

g = k.g
DT = k.DT
SEEDS = range(1847101, 1847113)
BANDS = {
    "grid": [s * j / 128 for j in range(1, 65) for s in (-1, 1)],
    **{str(j): [-(2.0**-j), 2.0**-j] for j in (12, 20, 32, 40)},
}


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def exact_fit(rows, targets):
    """Minimum norm solution w=A' (A A')^-1 y. Reject singular systems."""
    m = len(rows)
    x = [[Q(z) for z in row] for row in rows]
    gram = [[dot(a, b) for b in x] + [Q(t)] for a, t in zip(x, targets, strict=True)]
    for i in range(m):
        j = next((j for j in range(i, m) if gram[j][i]), None)
        if j is None:
            return None
        gram[i], gram[j] = gram[j], gram[i]
        p = gram[i][i]
        gram[i] = [a / p for a in gram[i]]
        for j in range(m):
            if j != i:
                gram[j] = [
                    a - gram[j][i] * b for a, b in zip(gram[j], gram[i], strict=True)
                ]
    coeff = [r[-1] for r in gram]
    w = [dot(coeff, col) for col in zip(*x, strict=True)]
    if any(dot(row, w) != t for row, t in zip(x, targets, strict=True)):
        raise ArithmeticError("exact constraints failed")
    return w


def advance(stack, token):
    """Consume one extra prefix token, keeping the same parameters."""
    x = stack.ctx.net.w["model.embed_tokens.weight"][[token]]
    count = Counter()
    caches = []
    for h, net, prev in zip(k.SITES, stack.nets, stack.prev, strict=True):
        saved, u, q = g.project(net, prev, x, count)
        caches.append(saved)
        x = g.emit(net, h, x, u, q, saved.state, count)
    return stack._replace(prev=tuple(caches))


def extract(stack, tick, key):
    """Get b, U, V, z, d, eps so the hidden vector is b+(U+tV)/R(t)."""
    prev = [k.t.expand(c, 2) for c in stack.prev]
    count = Counter()
    for i in range(tick + 1):
        x = stack.ctx.net.w["model.embed_tokens.weight"][[13, 14] if not i else [5, 5]]
        for j, h in enumerate(k.SITES):
            net = stack.nets[j]
            saved, u, q = g.project(net, prev[j], x, count)
            prev[j] = saved
            if i == tick and h == 4:
                query = g.s.unit(q).repeat_interleave(
                    saved.state.size(1) // q.size(1), 1
                )
                raw, _ = g.o.read(saved.state, query, None, "clean")
                gate = g.F.silu(net.linear(g.cache._MIX + "z_proj", u))
                w = torch.tensor([[1.0, -1.0], [1.0, -1.0]], dtype=DT)
                delta = k.reduced(q, key, w)
                origin = gate * raw.flatten(1)
                tangent = gate * delta.flatten(1)
                size = origin.size(-1) // net.c["linear_num_key_heads"]
                if size != 4 or bool(tangent[:, size:].any()):
                    raise ArithmeticError("unexpected grouping")
                zero = raw.clone()
                zero.flatten(1)[:, :size] = 0
                b = g.post(net, h, x, gate, zero, count)
                z, d = origin[:, :size], tangent[:, :size]
                prefix = g.cache._MIX
                proj = (
                    net.w[prefix + "out_proj.weight"][:, :size]
                    * net.w[prefix + "norm.weight"][:size]
                )
                eps = net.c["rms_norm_eps"]
                if eps <= 0:
                    raise ValueError("nonpositive denominator possible")
                return b, z @ proj.T, d @ proj.T, z, d, eps
            x = g.emit(net, h, x, u, q, saved.state, count)
    raise ValueError("missing site")


def expanded(frame, t):
    b, U, V, z, d, eps = frame
    t = t[:, None, None]
    scale = torch.sqrt((z + t * d).square().mean(-1, keepdim=True) + eps)
    return b + (U + t * V) / scale, scale.squeeze(-1)


def report(stack, tick, key, head, original):
    frame = extract(stack, tick, key)
    ts = torch.tensor([v for row in BANDS.values() for v in row], dtype=DT)
    writes = torch.stack((ts, -ts), -1)
    memory = k.drive(stack, tick, 4, key, writes).hidden[tick]
    direct = k.drive(stack, tick, 4, key, writes, True).hidden[tick]
    formula, scale = expanded(frame, ts)
    signs = k.u.SIGNS[k.CONFLICT, 0]
    score = memory @ head
    other = direct @ head
    short = formula @ head
    if not all(bool(torch.isfinite(z).all()) for z in (score, other, short, scale)):
        raise ArithmeticError("invalid score")
    margin = ts.sign()[:, None] * signs[None]

    def count(flag):
        return int(flag.sum())

    output = {}
    start = 0
    for label, values in BANDS.items():
        part = slice(start, start + len(values))
        start += len(values)

        def diff(value, part=part):
            return float(value[part].abs().max())

        output[label] = {
            "n": score[part].numel(),
            "margin": float((score[part] * margin[part]).min()),
            "fail": count(score[part] * margin[part] <= 0),
            "direct_fail": count(other[part] * margin[part] <= 0),
            "formula_fail": count(short[part] * margin[part] <= 0),
            "direct_disagreement": count(score[part].sign() != other[part].sign()),
            "direct_error": diff(score - other),
            "formula_error": diff(score - short),
            "hidden_error": diff(memory - formula),
        }
        if original:
            output[label]["ideal_gap"] = diff(score - ts[:, None] * signs[None] / scale)
    return output


def evaluate(seed):
    stack = k.t.make(seed)
    queries = k.drive(stack).queries
    cases = {}
    for tick in (0, 1):
        key = k.key_fit(queries[tick, 4])
        frame = extract(stack, tick, key)
        matrix = torch.cat(frame[:3])
        targets = [0] * 4 + k.u.SIGNS[k.CONFLICT, 0].tolist()
        w = exact_fit(matrix.tolist(), targets)
        if w is None:
            cases[str(tick)] = {"certified": False}
            continue
        head = torch.tensor([float(v) for v in w], dtype=DT)
        cases[str(tick)] = {
            "certified": True,
            "norm": float(head.norm()),
            "residual": float(
                (matrix @ head - torch.tensor(targets, dtype=DT)).abs().max()
            ),
            "prefix": {
                str(token): report(
                    stack if token == 0 else advance(stack, token),
                    tick,
                    key,
                    head,
                    token == 0,
                )
                for token in (0, 6, 7, 8)
            },
        }
    return cases


if __name__ == "__main__":
    k.t.setup()
    with torch.no_grad():
        print(
            json.dumps(
                {str(s): evaluate(s) for s in SEEDS}, sort_keys=True, allow_nan=False
            )
        )

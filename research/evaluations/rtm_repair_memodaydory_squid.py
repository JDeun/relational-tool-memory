"""SQUID. Protect today's read while improving the weakest possible next read.

Project every possible next *word* on the current convolution history. These
are deterministic functions of the network and prefix. No action is purchased
in this calculation. One packed byte carries the signs of eight inner products.
"""

import json
import math
from collections import Counter
from copy import deepcopy
from typing import NamedTuple

import rtm_repair_memodaydory_orca as o
import rtm_repair_memodaydory_oyster as y
import torch
from torch.nn import functional as F

MASTERS = tuple(2104001 + 100 * j for j in range(8))
INDEX = (0, 2, 5, 7)
COEFF = (16, 3, 8, 2)
SIZES = (4, 32)
FEE = 2
TOL = 1e-8
ANGLES = 64


def audit_seeds(masters):
    roles = ("network", "history", "test", "prefix")
    rows = [{k: s + i for i, k in enumerate(roles)} for s in masters]
    flat = [v for row in rows for v in row.values()]
    if len(set(flat)) != len(flat) or not all(2104001 <= x <= 2104999 for x in flat):
        raise ValueError("seed collision or out of range")
    return rows


class Rule(NamedTuple):
    first: int
    source: torch.Tensor
    polarity: torch.Tensor


def estimate(log):
    h = int(o.b.classify((log.a * log.reward * log.r[:, 2]).sum()))
    route = o.token(log.a, log.z) - 12
    evidence = log.r[:, :2] * (log.b * log.reward)[:, None]
    totals = torch.zeros((4, 2), dtype=torch.long).index_add_(0, route, evidence)
    source = totals.abs().argmax(1)
    return Rule(h, source, o.b.classify(totals[torch.arange(4), source]))


def direct(rule, r, env):
    a = rule.first * r[:, 2]
    bits = ((r[:, 0] > 0).long() + 2 * (r[:, 1] > 0).long()).byte()
    z = env.ask(a)
    route = o.token(a, z) - 12
    selected = 2 * ((bits.long() >> rule.source[route]) & 1) - 1
    b = selected * rule.polarity[route]
    return o.Observation(a, z, b, env.finish(a, b))


def future_axes(net, tail):
    """Adjoint of next raw read on heads 1 and 2 for all four legal tokens."""
    rows = []
    for word in range(12, 16):
        x = net.w["model.embed_tokens.weight"][word].expand(len(tail), -1)
        _, packed, decay, beta = o.g.cache._project(net, x)
        window = torch.cat((tail, packed[:, None]), 1)
        _, k, q = o.g.cache._parts(net, window.transpose(1, 2))
        q = o.g.s.unit(q).repeat_interleave(k.shape[2] // q.shape[1], 1)
        step = o.Terms(None, q, None, decay, beta.reshape(*k.shape[:-1]), k)
        rows.append(o.reverse(step, q / math.sqrt(q.size(-1)))[:, 1:3])
    return torch.stack(rows, dim=2)


def unit(v):
    length = v.norm(dim=-1, keepdim=True)
    if not (length > 0).all():
        raise ArithmeticError("degenerate direction")
    return v / length


def pack(products):
    # Low nibble = x, high nibble = w. Bits ordered by token 12..15.
    signs = products.reshape(-1, 8) >= 0
    return (signs.long() << torch.arange(8)).sum(1).byte()


def unpack(byte, source, route):
    return 2 * ((byte.long() >> (4 * source + route)) & 1) - 1


class Geometry(NamedTuple):
    axis: torch.Tensor
    signs: torch.Tensor
    margin: torch.Tensor


def directions(q, future, aligned):
    """Search independent axes per head. Opposite axes are sign-equivalent."""
    normal = unit(q[:, 1:3])
    e = F.one_hot(normal.abs().argmin(-1), 3).to(q.dtype)
    u = unit(e - normal * (normal * e).sum(-1, keepdim=True))
    grid = u.unsqueeze(2)
    if aligned:
        v = unit(torch.linalg.cross(normal, u))
        # Absolute margin has period pi. Evaluate 64 distinct unoriented axes.
        angle = torch.arange(ANGLES, dtype=q.dtype)[:, None] * (math.pi / ANGLES)
        grid = grid * angle.cos() + v.unsqueeze(2) * angle.sin()
    products = grid @ future.transpose(-1, -2)
    worst = products.abs().amin(-1)
    best = worst.argmax(2, keepdim=True)
    axis = grid.gather(2, best[..., None].expand(-1, -1, -1, 3)).squeeze(2)
    projections = products.gather(2, best[..., None].expand(-1, -1, -1, 4)).squeeze(2)
    return Geometry(axis, pack(projections), projections.abs().amin(2))


def write(step, reports, size, geometry=None):
    """First head writes c. With geometry, the next two heads write x,w."""
    delta = torch.zeros_like(step.cache.state)
    delta[:, 0, :, 0] = unit(step.q[:, 0]) * reports[:, 2, None] * size
    if geometry is not None:
        delta[:, 1:3, :, 0] = geometry.axis * reports[:, :2, None] * size
    return delta


def read(lower, delta, expanded):
    if delta is None:
        return lower.cache, o.b.raw(lower, lower.cache)
    if expanded:
        extra = (delta * lower.q[..., None]).sum(-2) / math.sqrt(lower.q.size(-1))
        return lower.cache, o.b.raw(lower, lower.cache) + extra
    cache = lower.cache._replace(state=lower.cache.state + delta)
    return cache, o.b.raw(lower, cache)


def advance(stack, upper, x, lower, delta, expanded):
    """Read after the layer-0 update and propagate that value into layers 2/4."""
    cache, raw = read(lower, delta, expanded)
    h1 = o.g.post(stack.nets[0], 0, x, lower.gate, raw, Counter())
    middle = o.project(stack.nets[1], upper[0], h1)
    h3 = o.emit(stack.nets[1], 2, h1, middle)
    hi, h4 = o.b.native(stack.nets[2], 4, upper[1], h3)
    state = o.State((cache, middle.cache, hi), delta if expanded else None)
    # The raw product is the entire readout, including coordinates not selected.
    return o.Record(state, h1, h3, h4, middle.key, middle.gate, middle.beta, raw)


def follow(stack, rule, first, signs, env):
    """Only committed caches, optional homogeneous difference and signs cross."""
    a = o.b.classify(first.logit[:, 0, 0] * rule.first)
    z = env.ask(a)
    token = o.token(a, z)
    x = stack.ctx.net.w["model.embed_tokens.weight"][token]
    lo, *upper = first.next.caches
    lower = o.project(stack.nets[0], lo, x)
    delta = first.next.residual
    if delta is not None:
        delta = o.transport(lower, delta)
    second = advance(stack, upper, x, lower, delta, delta is not None)
    route = token - 12
    source = rule.source[route]
    signed = unpack(signs, source, route) * rule.polarity[route]
    b = o.b.classify(signed * second.logit[torch.arange(len(a)), 1 + source, 0])
    return o.Observation(a, z, b, env.finish(a, b)), second


def grade(obs, teacher):
    a, _, b, d = obs
    hit = d == 1
    reference = teacher.y == 1
    return {
        "first": int((a == teacher.a).sum()),
        "second": int((b == teacher.b).sum()),
        "both": int(((a == teacher.a) & (b == teacher.b)).sum()),
        "hits": int(hit.sum()),
        "positive": int((a > 0).sum()),
        "net32": int(hit.sum()) * 32 - FEE * int((a > 0).sum()),
        "fixed": int((hit & ~reference).sum()),
        "lost": int((~hit & reference).sum()),
    }


def trial(stack, rule, upper, x, lower, delta, signs, env, teacher, c_read):
    first = advance(stack, upper, x, lower, delta, False)
    obs, second = follow(stack, rule, first, signs, deepcopy(env))
    start = advance(stack, upper, x, lower, delta, True)
    check, end = follow(stack, rule, start, signs, deepcopy(env))
    diffs = [o.difference(first, start), o.difference(second, end)]
    return {
        "metrics": grade(obs, teacher),
        "first_only": o.error(first.logit, c_read),
        "exact_maximum": max(e["maximum"] for d in diffs for e in d.values()),
        "mismatch": {
            key: int((a != b).sum())
            for key, a, b in zip(o.Observation._fields, obs, check, strict=True)
        },
    }


@torch.no_grad()
def evaluate(stack, rule, r, env, seed):
    n = len(r)
    prefix = 24 + torch.randint(4, (n,), generator=torch.Generator().manual_seed(seed))
    # Prefix and geometry computations receive no reports or feedback.
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(n)]
    lower = o.project(stack.nets[0], lo, x)
    future = future_axes(stack.nets[0], lower.cache.tail)
    geometry = {
        name: directions(lower.q, future, name == "aligned")
        for name in ("simple", "aligned")
    }
    simple, aligned = geometry.values()
    if (aligned.margin + TOL < simple.margin).any():
        raise AssertionError("grid must include the simple direction")
    teacher = direct(rule, r, deepcopy(env))
    results = {}
    for size in SIZES:
        _, c_only = read(lower, write(lower, r, size), False)
        for name, g in geometry.items():
            delta = write(lower, r, size, g)
            results[f"{name}_{size}"] = trial(
                stack, rule, upper, x, lower, delta, g.signs, env, teacher, c_only
            )
    return {
        "events": n,
        "tests_per_policy": 2 * n,
        "teacher": grade(teacher, teacher),
        "projection_rows": 4 * n,
        "geometry": {
            name: {
                "sign_bytes": g.signs.numel() * g.signs.element_size(),
                "dot_products": n * 8 * (ANGLES if name == "aligned" else 1),
                "minimum": float(g.margin.min()),
                "margin_sum": float(g.margin.sum()),
                "zero": int((g.margin == 0).sum()),
            }
            for name, g in geometry.items()
        },
        "margin_improved": int((aligned.margin > simple.margin + TOL).sum()),
        "results": results,
    }


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    rule = estimate(y.history(seeds["history"], 4096, wire, COEFF))
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    return {
        "wire": wire,
        "seeds": seeds,
        "rule": [rule.first, rule.source.tolist(), rule.polarity.tolist()],
        "result": evaluate(stack, rule, r, env, seeds["prefix"]),
    }


def summarize(rows):
    def merge(items, key):
        if isinstance(items[0], dict):
            return {k: merge([r[k] for r in items], k) for k in items[0]}
        if key == "minimum":
            return min(items)
        return max(items) if key in ("maximum", "exact_maximum") else sum(items)

    total = merge(rows, "")
    for name, stats in total["results"].items():
        stats["expanded_ok"] = stats["exact_maximum"] <= TOL and not any(
            stats["mismatch"].values()
        )
        for metric in ("hits", "net32"):
            gain = [
                row["results"][name]["metrics"][metric] - row["teacher"][metric]
                for row in rows
            ]
            stats["leave_" + metric] = sum(gain) - max(gain)
    return total


if __name__ == "__main__":
    table = audit_seeds(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summary = {}, {}
    for j, group in enumerate(("dev", "test")):
        rows[group] = [
            run(table[4 * j + i], groups[group][k]) for i, k in enumerate(INDEX)
        ]
        summary[group] = summarize([row["result"] for row in rows[group]])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary,
                "tol": TOL,
                "accounting": {
                    "seed_count": sum(map(len, table)),
                    "angle_count": ANGLES,
                    "fee32": FEE,
                    "note": "Grid uses k*pi/64 because absolute projection is pi-periodic. Four prospective lower projections and adjoints per event shared across variants. Both axes retain 8 signs total in one uint8 per event, separately for each method. Expanded control additionally carries 24 FP64 cells. Teacher carries two signs in one uint8. The selected second word is projected again; audit traces are excluded from state counts.",
                    "metrics": "hits and net32 = 32*hits - 2*positive. first/second/both match direct choices. fixed/lost favor physical path. first_only compares all first raw components to c alone. Geometry margins are per event and report head. Policies share exogenous draws only.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )

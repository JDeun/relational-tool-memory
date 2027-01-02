"""KRILL. A bounded reversible code on one current-query null direction.

Storage casts apply to the selected two columns only. The carried unit vector
and arithmetic are double. There is a real 3-scalar side cost. The control
can instead keep one sign after the first action has already been emitted.
"""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_nautilus as n
import torch

o = n.o
DT = o.DT
SIGNS = (-1, 1)
TYPES = {"double": DT, "half": torch.float16, "bfloat": torch.bfloat16}
ROLES = ("model", "train", "test", "prefix")


def audit(masters):
    rows = [{name: s + i for i, name in enumerate(ROLES)} for s in masters]
    seeds = [v for p in rows for v in p.values()]
    if len(seeds) != len(set(seeds)) or not all(2004001 <= v < 2005000 for v in seeds):
        raise ValueError("seed collision or range")
    return rows


def sample(g, size, wire):
    s, t, d = wire
    A, B, Z, Y = (n.signs(size, g) for _ in range(4))
    noise = torch.randint(32, (size, 4), generator=g)
    x = s * A * torch.where(noise[:, 0] < 27, 1, -1)
    w = t * B * x * torch.where(noise[:, 1] < 30, 1, -1)
    return torch.stack((x, w), 1), n.World(A, B, Z, Y, d, noise[:, 2:])


def ask(world, a):
    return n.emit(a, world.A, world.Z, world.noise[:, 0], 28)


def past(seed, wire):
    g = n.rng(seed)
    data, env = sample(g, 4096, wire)
    a, b = n.signs(len(data), g), n.signs(len(data), g)
    return n.Log(data, a, ask(env, a), b, env.finish(a, b) * env.Y)


class Chart(NamedTuple):
    polarity: int
    responses: torch.Tensor


def compile_actions(q):
    # Select the chart using only the fitted action table, not the true wiring.
    reports = torch.tensor(list(product(SIGNS, repeat=2)))
    x, w = reports.T
    a = n.first(q, reports)
    if not torch.equal(a, x * a[-1]):
        return None
    signs = []
    for u, z in product(SIGNS, repeat=2):
        b = n.second(q, reports, torch.full_like(x, u), torch.full_like(x, z))
        if not torch.equal(b, x * w * b[-1]):
            return None
        signs.append(int(b[-1]))
    return Chart(int(a[-1]), torch.tensor(signs))


def encode(chart, reports):
    x, w = reports.long().T
    return torch.stack((chart.polarity * x, x * w), 1)


def respond(chart, v, a, z):
    return v * chart.responses[o.token(a, z) - 12]


def side(chart, reports, query, finish, single):
    if single:
        # Emit a, then retain just the relation sign across the reply boundary.
        x, w = reports.T
        a = x * chart.polarity
        v = x * w
    else:
        a, v = encode(chart, reports).T
    z = query(a)
    b = respond(chart, v, a, z)
    return o.Observation(a, z, b, finish(a, b))


def axis(q):
    pivot = q.abs().argmin(1)
    basis = torch.nn.functional.one_hot(pivot, num_classes=q.size(1)).to(q.dtype)
    v = o.b.orthogonal(basis, q)
    return v / torch.linalg.vector_norm(v, dim=1, keepdim=True)


def project(m, u):
    return (u[:, :, None] * m).sum(1)


def replace(m, u, r, y):
    return m + u[:, :, None] * (y - r)[:, None]


def pack(m, u, signs):
    if not (signs.abs() == 1).all():
        raise ValueError("nonbinary encoding")
    r = project(m, u)
    return replace(m, u, r, 2 * signs + r / (1 + r.abs()))


def unpack(m, u):
    y = project(m, u)
    bits = o.b.classify(y)
    r = y - 2 * bits
    invalid = (r.abs() >= 1).any(1)
    # An invalid estimate must never count as an exact restoration.
    safe = torch.where(invalid[:, None], torch.zeros_like(r), r)
    return bits, replace(m, u, y, safe / (1 - safe.abs())), invalid


def write_head(cache, m):
    mat = cache.state.clone()
    mat[:, 0] = m
    return cache._replace(state=mat)


def round_head(m, dtype):
    return m.to(dtype).to(DT)


def upper(stack, prev, x, step):
    h1 = o.emit(stack.nets[0], 0, x, step)
    mid, h3 = o.b.native(stack.nets[1], 2, prev[1], h1)
    hi, h4 = o.b.native(stack.nets[2], 4, prev[2], h3)
    return (step.cache, mid, hi), (h1, h3, h4)


def update(stack, old, word):
    x = stack.ctx.net.w["model.embed_tokens.weight"][word]
    step = o.project(stack.nets[0], old[0], x)
    return upper(stack, old, x, step)


def compare(left, right):
    return [o.error(x, y) for x, y in zip(left, right, strict=True)]


def cache_errors(left, right):
    return compare([v for c in left for v in c], [v for c in right for v in c])


def maximum(items):
    return max(e["maximum"] for e in items)


def read_after(stack, committed, u, chart, query, finish, mode):
    # This boundary carries no x,w, clean activations, or prefix.
    first = committed[0]
    m = first.state[:, 0]
    if mode == "off":
        decoded = o.b.classify(project(m, u))
        restored = m
        invalid = torch.zeros(len(m), dtype=torch.bool)
    else:
        decoded, restored, invalid = unpack(m, u)
    a, v = decoded.T
    z = query(a)
    clean = (write_head(first, restored), *committed[1:])
    later = update(stack, clean, o.token(a, z))
    b = respond(chart, v, a, z)
    return o.Observation(a, z, b, finish(a, b)), clean, later, int(invalid.sum())


def run_mode(stack, prefix, chart, reports, query, finish, mode, dtype):
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(reports))]
    step = o.project(stack.nets[0], prefix[0], x)
    original = step.cache.state[:, 0]
    u = axis(step.q[:, 0])
    bits = encode(chart, reports)
    if mode == "reversed":
        bits[:, 1] *= -1
    edited = original if mode == "off" else pack(original, u, bits)
    state = write_head(step.cache, round_head(edited, dtype))
    committed, h = upper(stack, prefix, x, step._replace(cache=state))
    obs, recovered, (after, h2), bad = read_after(
        stack, committed, u, chart, query, finish, mode
    )
    # Matched control rounds the same columns and uses the same observed token.
    blank = write_head(step.cache, round_head(original, dtype))
    baseline, h0 = upper(stack, prefix, x, step._replace(cache=blank))
    normal, h3 = update(stack, baseline, o.token(obs.a, obs.z))
    boundary = cache_errors(recovered, baseline)
    suffix = cache_errors(after, normal)
    return obs, {
        "first_hidden": maximum(compare(h, h0)),
        "reconstruction": maximum(boundary),
        "next_hidden": maximum(compare(h2, h3)),
        "next_cache": maximum(suffix),
        "invalid": bad,
        "different_entries": int(
            (recovered[0].state.to(dtype) != blank.state.to(dtype)).sum()
        ),
        "changed_top": o.error(after[2].state, normal[2].state)["changed"],
    }


@torch.no_grad()
def run(plan, wire):
    q, cell, effects = n.estimate(past(plan["train"], wire))
    chart = compile_actions(q)
    out = {"wire": wire, "seeds": plan, "effects": effects, "ok": chart is not None}
    if chart is None:
        return out
    reports, env = sample(n.rng(plan["test"]), 512, wire)
    data = n.inputs(plan["prefix"], 24, reports)
    stack = o.t.make(plan["model"])
    prefix = o.setup(stack, data)

    def request(a):
        return ask(env, a)

    paths = {
        "sparse": n.direct(q, reports, request, env.finish),
        "cell": n.direct(cell, reports, request, env.finish),
        "external_two": side(chart, reports, request, env.finish, False),
        "external_one": side(chart, reports, request, env.finish, True),
    }
    checks = {}
    for mode, dtype in {**TYPES, "off": DT, "reversed": DT}.items():
        paths[mode], checks[mode] = run_mode(
            stack, prefix, chart, reports, request, env.finish, mode, dtype
        )
    flags = {}
    ref = paths["double"]
    for k, p in paths.items():
        ok1 = p.a == env.A
        ok2 = p.b == env.second_key(p.a)
        correct = p.y == env.Y
        baseline = ref.y == env.Y
        flags[k] = {
            "first": int(ok1.sum()),
            "second": int(ok2.sum()),
            "both": int((ok1 & ok2).sum()),
            "answer": int(correct.sum()),
            "fixed": int((baseline & ~correct).sum()),
            "lost": int((~baseline & correct).sum()),
            "different_events": int(
                torch.stack([v != w for v, w in zip(p, ref, strict=True)]).any(0).sum()
            ),
        }
    out.update(
        chart=[chart.polarity, *chart.responses.tolist()], checks=checks, metrics=flags
    )
    return out


def summarize(rows):
    valid = [r for r in rows if r["ok"]]
    out = {
        "n": len(valid) * 512,
        "compiled": len(valid),
        "failures": len(rows) - len(valid),
    }
    if not valid:
        return out

    def collect(key):
        return {
            k: {
                m: (
                    max
                    if m
                    in ("first_hidden", "reconstruction", "next_hidden", "next_cache")
                    else sum
                )(r[key][k][m] for r in valid)
                for m in v
            }
            for k, v in valid[0][key].items()
        }

    checks = collect("checks")
    scores = collect("metrics")
    out.update(checks=checks, metrics=scores)
    out["reversible_double"] = not out["failures"] and all(
        v <= o.TOL for key, v in checks["double"].items() if key != "different_entries"
    )
    out["equivalent_choices"] = not out["failures"] and all(
        scores[k]["different_events"] == 0
        for k in ("sparse", "external_two", "external_one")
    )
    return out


if __name__ == "__main__":
    plans = audit([2004001 + 100 * j for j in range(8)])
    o.t.setup()
    rows = [run(p, w) for p, w in zip(plans, n.WIRES, strict=True)]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "accounting": {
                    "direction_fp64_scalars": 3,
                    "external_relation_bits_after_action": 1,
                    "written_head_cells": 6,
                    "purchases_per_policy_per_event": 2,
                    "precision": "Round only the selected stored head. Compare with the same boundary cast without editing.",
                    "note": "Direct classifier of state, not native token logits. Floating reversibility means tolerance, not bit identity.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )

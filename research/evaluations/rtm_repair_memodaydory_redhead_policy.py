"""REDHEAD. Value of an observation and value of a deeper representation.

Current responses are unknown until every table is committed. Each request
reads only its own signal and the response for its chosen action.
"""

from itertools import product

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p

DIRECT = ("emb", "lin0", "l0", "lin2", "l2", "lin4", "l4", "output")
CHOICES = (*DIRECT, "native")
DEPTH = {
    "emb": -1,
    "lin0": 0,
    "l0": 0,
    "lin2": 2,
    "l2": 2,
    "lin4": 4,
    "l4": 4,
    "output": 2,
    "native": 2,
    "written": 0,
    "removed": 2,
    "opposite": 2,
}
FLAGS = ("usesEmb", "uses0", "uses2", "uses4", "usesOutput", "usesWrite")
PLANS = ("emb", "zero", "two", "four", "output", "native")


def category(method):
    if method in ("native", "output", "emb"):
        return method
    return {0: "zero", 2: "two", 4: "four"}[DEPTH[method]]


def radii(laws):
    return tuple(
        max(abs(a[i] - b[i]) for pair in laws for _, a, b in pair) for i in (0, 1)
    )


def fixed_map_value(parts, q, actions, law):
    """Sum unconditional correct mass for a previously chosen decoder."""
    x, y = p.outcomes(parts)
    rate = 0.0
    for i, (prior, prob) in enumerate(((1 - q, x), (q, y))):
        for bit, answer in enumerate(actions):
            mass = law[i] if bit else 1 - law[i]
            rate += prior * mass * (prob if answer else 1 - prob)
    return rate - p.COST


def secure(parts, q, law, eps):
    fallback = g.no_source(parts, q, law)
    base = p.value(parts, q, law, fallback)
    actions = [g.answer(g.early(parts, q, law, 1, b)[0]) for b in (0, 1)]
    for a, b in product((-1, 1), repeat=2):
        corner = tuple(
            min(1.0, max(0.0, s + sign * d))
            for sign, d, s in zip((a, b), eps, law, strict=True)
        )
        if fixed_map_value(parts, q, actions, corner) <= base + p.TOL:
            return fallback
    return 1


def inspection(parts, q, law, kind, eps):
    if kind == "noSource":
        return g.no_source(parts, q, law)
    act = p.choose(parts, q, law, kind)
    if act != 1 or kind in ("alwaysS", "alwaysBest", "nominal", "reference"):
        return act
    return secure(parts, q, law, eps)


def final(values, parts, method, q, law, act, reply, role, fold=False):
    if method == "emb":
        fresh = parts
        code = 0
    else:
        source = 1 - role if method == "opposite" else role
        name = "native" if method == "opposite" else method
        if name in ("output", "native", "written", "removed"):
            info = values[name][source]
            code = source + 1 if name in ("native", "written") else 3
        else:
            info = values[name]
            code = 3
        fresh = tuple((x + y) / 2 for x, y in zip(parts, info, strict=True))
    updated, r = p.observe(fresh, q, law, act, reply)
    return g.margin(updated, r, fold), code


def winner(gains, options):
    peak = max(gains[k] for k in options)
    return next(k for k in options if gains[k] >= peak - p.TOL)


def train(examples, eps):
    """Training-only expectations. Include gains and losses per depth, not just net accuracy."""
    changes = [{k: [0.0, 0.0] for k in CHOICES} for _ in range(9)]
    mass = [0.0] * 10
    work = [0.0] * 10
    for values, truth, ctx, length in examples:
        parts = tuple(values["emb"])
        law = ctx.channel
        for signal in (0, 1):
            q = p.posterior(ctx.q, signal, p.PASSIVE)
            act = inspection(parts, q, law, "internal", eps)
            for bit, row in enumerate(g.masses(truth, ctx, signal, act)):
                if sum(row) == 0:
                    continue
                old, role = g.early(parts, q, law, act, bit)
                index = g.levels(act, old)
                mass[index] += sum(row)
                work[index] += sum(row) * length
                if index < 0:
                    continue
                for method in CHOICES:
                    prob, _ = final(values, parts, method, q, law, act, bit, role)
                    if g.answer(old) != g.answer(prob):
                        changes[index][method][0] += row[g.answer(prob)]
                        changes[index][method][1] += row[g.answer(old)]
    plans = {"internal": [], "direct": []}
    for group in changes:
        gains = {name: a - b for name, (a, b) in group.items()}
        plans["internal"].append(winner(gains, CHOICES))
        plans["direct"].append(winner(gains, DIRECT))
    stats = {
        "gains": [[group[x] for x in CHOICES] for group in changes],
        "mass": mass,
        "rows": work,
    }
    for key, methods in plans.items():
        stats["plan_" + key] = [CHOICES.index(m) for m in methods]
        stats["expectedRows_" + key] = [
            sum(w for m, w in zip(methods, work[:9], strict=True) if DEPTH[m] >= layer)
            for layer in range(5)
        ]
    return plans, stats


def choose(kind, index, plans):
    if kind in ("linear", "quad"):
        return "emb"
    if kind in (*DIRECT, "written"):
        return kind
    if kind == "full":
        return "native"
    if index < 0:
        return "emb"
    if kind == "direct":
        return plans["direct"][index]
    decision = plans["internal"][index]
    if decision == "native" and kind in ("removed", "opposite"):
        return kind
    return decision


def compile_one(values, ctx, kind, plans, eps):
    parts = tuple(values[kind if kind in ("linear", "quad") else "emb"])
    law = ctx.reference if kind == "reference" else ctx.channel

    def answer(x):
        return g.answer(x) ^ ctx.sign

    start = g.margin(parts, ctx.q)
    record = {
        "base": answer(start),
        "early": [],
        "action": [],
        "route": [],
        "post": [],
        "bits": [],
    }
    scores = [start]
    used = []
    for signal in (0, 1):
        q = p.posterior(ctx.q, signal, p.PASSIVE)
        passive = g.margin(parts, q)
        act = inspection(parts, q, law, kind, eps)
        record["early"].append(answer(passive))
        record["action"].append(act)
        scores.append(passive)
        post, bits, codes, detail = [], [], [], []
        for bit in (0, 1):
            shallow, role = g.early(parts, q, law, act, bit)
            method = choose(kind, g.levels(act, shallow), plans)
            prob, code = final(
                values, parts, method, q, law, act, bit, role, kind == "fold"
            )
            post.append(answer(shallow))
            bits.append(answer(prob))
            codes.append(code)
            detail.append(PLANS.index(category(method)))
            scores.extend((shallow, prob))
        record["post"].append(post)
        record["bits"].append(bits)
        record["route"].append(codes)
        used.append(detail)
    return record, scores, used

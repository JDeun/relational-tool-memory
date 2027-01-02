"""EIDER. Choose which representation to read before decoding either command.

The endpoint lexical read, posterior and optional source test precede the
branch. For audit we compile every potential response with no current labels.
"""

from itertools import product

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p
from rtm_repair_memodaydory_redhead_policy import winner

DIRECT = (
    "end",
    "single",
    "lex",
    "linear",
    "emb",
    "position",
    "lin0",
    "l0",
    "singleL2",
    "lin2",
    "l2",
    "output",
    "lin4",
    "l4",
)
CHOICES = (*DIRECT, "native")
DEPTH = {
    "end": 0,
    "single": 0,
    "lex": 0,
    "linear": 0,
    "emb": 0,
    "position": 0,
    "lin0": 1,
    "l0": 1,
    "singleL2": 3,
    "lin2": 3,
    "l2": 3,
    "output": 3,
    "lin4": 5,
    "l4": 5,
    "native": 3,
    "removed": 3,
    "opposite": 3,
    "written": 1,
}
PLANS = (
    "end",
    "single",
    "lex",
    "linear",
    "emb",
    "position",
    "zero",
    "singleL2",
    "two",
    "four",
    "output",
    "native",
)


def category(method):
    if method in PLANS:
        return method
    if method in ("removed", "opposite"):
        return "native"
    return {1: "zero", 3: "two", 5: "four"}[DEPTH[method]]


def inspection(end, q, law, kind, eps):
    if kind == "stop":
        return 0
    if kind == "alwaysS":
        return 1
    nominal = kind == "nominal"
    diff = max(0.0, abs(end[1] - end[0]) - (0 if nominal else 0.25))
    # Keep the estimated source decoder fixed when evaluating each corner.
    choose = [g.answer(p.posterior(q, b, law)) for b in (0, 1)]
    if choose[0] == choose[1] or diff == 0:
        return 0
    lower = 1.0
    for signs in product((-1, 1), repeat=2):
        corner = [
            min(1.0, max(0.0, law[i] + (0 if nominal else eps[i] * signs[i])))
            for i in range(2)
        ]
        mass = sum(
            w * (v if b else 1 - v)
            for r, (w, v) in enumerate(zip((1 - q, q), corner, strict=True))
            for b in (0, 1)
            if choose[b] == r
        )
        lower = min(lower, mass)
    return int(0.5 * diff * (lower - max(q, 1 - q)) > p.COST + p.TOL)


def cell(end, r):
    confidence = max(r, 1 - r)
    same = g.answer(end[0]) == g.answer(end[1])
    return 3 * int(same) + int(confidence >= 0.75) + int(confidence >= 0.9)


def read(values, end, method, r, fold=False):
    role = g.answer(r)
    code = 0 if DEPTH[method] == 0 else 3
    if method == "end":
        fields = (0.5, 0.5, *end)
    elif method in ("single", "singleL2"):
        name = "lex" if method == "single" else "l2"
        cmd = [0.5, 0.5]
        cmd[role] = values[name][role]
        fields = (*cmd, *values[name][2:])
    elif method in ("output", "native", "removed", "opposite", "written"):
        direction = role ^ int(method == "opposite")
        fields = values["native" if method == "opposite" else method][direction]
        if method in ("native", "opposite", "written"):
            code = 1 + direction
    else:
        fields = values[method]
    return g.margin(fields, r, fold), code


def train(examples):
    changes = [{k: [0.0, 0.0] for k in CHOICES} for _ in range(6)]
    mass = [0.0] * 6
    work = [0.0] * 6
    for values, truth, ctx, length, eps in examples:
        end = values["lex"][2:]
        for z in (0, 1):
            q = p.posterior(ctx.q, z, p.PASSIVE)
            act = inspection(end, q, ctx.channel, "internal", eps)
            for bit, row in enumerate(g.masses(truth, ctx, z, act)):
                if not sum(row):
                    continue
                r = p.posterior(q, bit, ctx.channel) if act else q
                idx = cell(end, r)
                mass[idx] += sum(row)
                work[idx] += length * sum(row)
                old = g.answer(read(values, end, "end", r)[0])
                for name in CHOICES:
                    y = g.answer(read(values, end, name, r)[0])
                    if y != old:
                        changes[idx][name][0] += row[y]
                        changes[idx][name][1] += row[old]
    plans = {"internal": [], "direct": []}
    for totals in changes:
        gains = {k: a - b for k, (a, b) in totals.items()}
        for key, options in (("internal", CHOICES), ("direct", DIRECT)):
            plans[key].append(winner(gains, options))
    stats = {
        "mass": mass,
        "rows": work,
        "changes": [[v[k] for k in CHOICES] for v in changes],
    }
    for key, plan in plans.items():
        stats["plan_" + key] = [CHOICES.index(x) for x in plan]
        stats["expectedRows_" + key] = [
            sum(w for m, w in zip(plan, work, strict=True) if DEPTH[m] > j)
            for j in range(5)
        ]
    return plans, stats


def choose(kind, idx, plans):
    if kind in DIRECT or kind == "written":
        return kind
    if kind == "direct":
        return plans["direct"][idx]
    if kind in ("full", "fullRemoved", "fullOpposite"):
        return {"full": "native", "fullRemoved": "removed", "fullOpposite": "opposite"}[
            kind
        ]
    m = plans["internal"][idx]
    if m == "native" and kind in ("removed", "opposite"):
        return kind
    return m


def compile_one(values, ctx, kind, plans, eps):
    end = values["lex"][2:]
    eager = kind == "eager"
    parts = tuple(values["lex"]) if eager else (0.5, 0.5, *end)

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
    for z in (0, 1):
        q = p.posterior(ctx.q, z, p.PASSIVE)
        passive = g.margin(parts, q)
        act = (
            p.choose(parts, q, ctx.channel)
            if eager
            else inspection(end, q, ctx.channel, kind, eps)
        )
        record["early"].append(answer(passive))
        record["action"].append(act)
        scores.append(passive)
        detail = []
        for k in ("post", "bits", "route"):
            record[k].append([])
        for bit in (0, 1):
            post, r = p.observe(parts, q, ctx.channel, act, bit)
            shallow = g.margin(post, r)
            if eager:
                method = "lex"
                prob, code = shallow, 0
            else:
                method = choose(kind, cell(end, r), plans)
                prob, code = read(values, end, method, r, kind == "fold")
            record["post"][-1].append(answer(shallow))
            record["bits"][-1].append(answer(prob))
            record["route"][-1].append(code)
            detail.append(PLANS.index(category(method)))
            scores.extend((shallow, prob))
        used.append(detail)
    return record, scores, used

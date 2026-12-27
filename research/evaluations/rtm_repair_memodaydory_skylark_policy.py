"""SKYLARK. Read the leading command first and choose one inspection.

Only the final decision can use the remaining probability in the partial
policies. A later Dory field may depend on a change in the leading field.
"""

from functools import lru_cache
from typing import NamedTuple

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p
from rtm_repair_memodaydory_pintail_policy import adjusted, bounds, calibration

RAW = {
    "tri": 0,
    "lex": 0,
    "linear": 0,
    "emb": 0,
    "project": 0,
    "l0": 1,
    "l2": 3,
    "l4": 5,
    "lin0": 1,
    "lin2": 3,
    "lin4": 5,
}
BOTH = ("both", "bothFull", "bothDirect", "bothRaw", "bothHybrid")
FINAL_WORD = ("finish", "midpoint", "mean", "robust", "bothDirect", "stop", "alwaysS")
PLAIN = {
    "adaptive0": ("l0", 1),
    "adaptive2": ("l2", 3),
    "adaptive4": ("lin4", 5),
    "adaptiveProduct": ("project", 0),
    "bothRaw": ("l2", 3),
}


class Plan(NamedTuple):
    cal: tuple
    banks: tuple


def plan(rows, truth):
    from rtm_repair_memodaydory_skylark_value import bank

    cal = calibration(rows, truth)
    n = len(rows)
    xs = (cal[10 : 10 + n], cal[10 + n :])
    if not n or len(xs[1]) != n:
        raise ValueError("missing held-out estimates")
    return Plan(cal, tuple(map(bank, xs)))


def word(values, j, policy):
    return adjusted(values["tri"][j], j, policy.cal)


def prepare(values, policy, kind):
    j = values["first"]
    end = tuple(values["lin4" if values["unknown"][2] else "tri"][2:])
    cmd = [0.5, 0.5]
    if kind in BOTH:
        order = (j, 1 - j)
    elif g.answer(end[0]) == g.answer(end[1]):
        order = ()
    else:
        order = (j,)
        if kind == "mean":
            cmd[1 - j] = policy.banks[1 - j].mean
    for pos in order:
        cmd[pos] = word(values, pos, policy)
    return (*cmd, *end), order


@lru_cache(maxsize=16384)
def inspect(j, x, end, prior, z, channel, distribution, robust):
    from rtm_repair_memodaydory_skylark_value import choose

    return int(choose(j, x, end, prior, z, channel, distribution, robust))


def action(kind, parts, order, ctx, policy, z, q):
    if kind in ("stop", "alwaysS"):
        return p.choose(parts, q, ctx.channel, kind)
    if not order or g.answer(parts[2]) == g.answer(parts[3]):
        return 0
    if kind in BOTH or kind in ("midpoint", "mean"):
        return p.choose(parts, q, ctx.channel)
    j = order[0]
    return inspect(
        j,
        parts[j],
        parts[2:],
        ctx.q,
        z,
        tuple(ctx.channel),
        policy.banks[1 - j],
        kind == "robust",
    )


def decide(values, kind, policy, order, first, q, law, act, bit):
    seen, r = p.observe(first, q, law, act, bit)
    role = g.answer(r)
    end = first[2:]
    end_depth = 5 if values["unknown"][2] else 0
    length = len(order)
    j = values["first"]

    def result(prob, code, words, depth, heads, reason):
        fork = max(0, depth - 1) if end_depth and code in (1, 2) else 0
        layers = max(depth, end_depth) + fork
        return prob, code, [words, layers, heads, reason, j]

    def score(fields):
        fresh, _ = p.observe(tuple(fields), q, law, act, bit)
        return g.margin(fresh, r, kind == "fold")

    def both_words():
        return score((word(values, 0, policy), word(values, 1, policy), *end))

    if kind in RAW:
        plain = kind == "tri"
        return result(
            score(values[kind]),
            3 if RAW[kind] else 0,
            2 if plain else length,
            RAW[kind],
            0 if plain else 2,
            4,
        )
    if kind == "mixed":
        return result(both_words(), 0, 2, 0, 0, 4)
    if g.answer(end[0]) == g.answer(end[1]):
        prob = g.margin(seen, r)
        if g.answer(prob) != g.answer(end[0]) or g.answer(prob) != g.answer(
            both_words()
        ):
            raise ArithmeticError("Invalid constant finish")
        return result(prob, 0, length, 0, 0, 0)
    a, b = bounds(j, seen[j], end, r)
    if g.answer(a) == g.answer(b):
        prob = g.margin(seen, r)
        if g.answer(prob) != g.answer(a) or g.answer(prob) != g.answer(both_words()):
            raise ArithmeticError("Invalid one-field certificate")
        return result(prob, 0, length, 0, 0, 1)
    if kind in FINAL_WORD or (kind == "bothHybrid" and not any(values["unknown"][:2])):
        return result(both_words(), 0, 2, 0, 0, 2)

    # For a partial read freeze the first probability BEFORE Bayes updating.
    # score() conditions each field on the single observed result once.
    whole = kind in (
        "full",
        "removed",
        "fullOpposite",
        "bothFull",
        "output",
        "hidden",
        "bothHybrid",
    )
    if kind in PLAIN or kind == "bothHybrid":
        key, depth = ("lin4", 5) if kind == "bothHybrid" else PLAIN[kind]
        path = values[key]
        code = 3 if depth else 0
    else:
        source = role ^ int(kind in ("opposite", "fullOpposite"))
        if kind in ("offNext", "removed"):
            key, depth, code = "removed", 3, 3
        elif kind == "output":
            key, depth, code = "output", 3, 3
        elif kind == "hidden":
            key, depth, code = "written", 1, source + 1
        elif kind in (
            "internal",
            "full",
            "both",
            "bothFull",
            "fold",
            "opposite",
            "fullOpposite",
        ):
            key, depth, code = "native", 3, source + 1
        else:
            raise ValueError("Unknown conditional path")
        path = values[key][source]
    fields = [*path[:2], *end]
    if not whole:
        fields[j] = first[j]
    return result(score(fields), code, length, depth, 2 if whole else 1, 3)


def compile_one(values, ctx, kind, cal):
    first, order = prepare(values, cal, kind)
    law = ctx.channel

    def answer(x):
        return g.answer(x) ^ ctx.sign

    start = g.margin(first, ctx.q)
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
        passive = g.margin(first, q)
        act = action(kind, first, order, ctx, cal, z, q)
        record["early"].append(answer(passive))
        record["action"].append(act)
        scores.append(passive)
        detail = []
        for k in ("post", "bits", "route"):
            record[k].append([])
        for bit in (0, 1):
            observed, r = p.observe(first, q, law, act, bit)
            shallow = g.margin(observed, r)
            prob, code, reads = decide(
                values, kind, cal, order, first, q, law, act, bit
            )
            for k, v in (
                ("post", answer(shallow)),
                ("bits", answer(prob)),
                ("route", code),
            ):
                record[k][-1].append(v)
            detail.append(reads)
            scores.extend((shallow, prob))
        used.append(detail)
    return record, scores, used

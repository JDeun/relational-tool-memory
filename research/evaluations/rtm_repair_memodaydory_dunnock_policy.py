"""DUNNOCK. Certify the eager decision before reading the second command.

All probabilities are computed for offline equivalence checks. Choice and
decision certificates separately count the rows a lazy executor can skip.
"""

from functools import lru_cache

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p
from rtm_repair_memodaydory_dunnock_cert import certify
from rtm_repair_memodaydory_pintail_policy import bounds
from rtm_repair_memodaydory_skylark_policy import RAW, inspect, word

INTEGRATE = (
    "integrated",
    "full",
    "intFold",
    "intRaw",
    "removed",
    "fullOpposite",
    "robust",
)
WORDS = (
    "finish",
    "integrated",
    "context",
    "midpoint",
    "robust",
    "stop",
    "alwaysS",
    "uncut",
    "endSwap",
)
SWAPS = ("endSwap", "nativeSwap")
DIRECT = {
    "adaptive0": ("l0", 1),
    "adaptive2": ("l2", 3),
    "intRaw": ("l0", 1),
    "adaptive4": ("lin4", 5),
    "adaptiveProduct": ("project", 0),
}
PATHS = {
    "lateFit": "lateFit",
    "fixedFit": "fixedFit",
    "internal": "native",
    "full": "native",
    "fold": "folded",
    "intFold": "folded",
    "opposite": "native",
    "fullOpposite": "native",
    "offNext": "removed",
    "removed": "removed",
    "output": "late",
    "frozen": "frozen",
    "hidden": "residual",
    "nativeSwap": "native",
}


def prepare(values, policy, kind):
    j = values["first"]
    end = (
        tuple(values["lin4"][2:] if kind == "context" else values["isolated"])
        if values["unknown"][2]
        else tuple(values["tri"][2:])
    )
    cmd = [0.5, 0.5]
    if kind in INTEGRATE or kind in ("midpoint", "stop", "alwaysS"):
        order = (j,)
    else:
        order = (j, 1 - j)
    for pos in order:
        cmd[pos] = word(values, pos, policy)
    return (*cmd, *end), order


@lru_cache(maxsize=65536)
def eager(parts, q, law, j):
    # A successful certificate has no access to parts[1-j]. Run the
    # true eager policy as the reference and as a fallback on misses.
    proof = certify(j, parts[j], parts[2:], q, law)
    chosen = p.choose(parts, q, law)
    if proof is None:
        return chosen, 2
    if chosen != proof:
        raise ArithmeticError("choice certificate failed")
    return proof, 1


def action(kind, parts, order, ctx, policy, z, q):
    law = tuple(ctx.channel)
    if kind in ("stop", "alwaysS"):
        return p.choose(parts, q, law, kind), 1
    if g.answer(parts[2]) == g.answer(parts[3]):
        if p.choose(parts, q, law) != 0:
            raise ArithmeticError("nonconstant finish at tolerance")
        return 0, 2 if kind == "uncut" else 0
    j = order[0]
    if kind == "midpoint":
        return p.choose(parts, q, law), 1
    if kind in INTEGRATE:
        return inspect(
            j, parts[j], parts[2:], ctx.q, z, law, policy.banks[1 - j], kind == "robust"
        ), 1
    if kind == "uncut":
        return p.choose(parts, q, law), 2
    return eager(parts, q, law, j)


def decide(values, kind, policy, first, q, law, act, bit, pre):
    seen, r = p.observe(first, q, law, act, bit)
    role = g.answer(r)
    j = values["first"]
    end = first[2:]
    unknown = values["unknown"][2]
    isolated = 5 if unknown and kind != "context" else 0
    extra = 5 if unknown and (kind == "context" or kind in SWAPS) else 0

    def result(prob, code, words, depth, heads, reason):
        # nativeSwap may need a separate original for the contextual ending.
        layers = depth + extra if code in (1, 2) else max(depth, extra)
        return prob, code, [words, layers, heads, reason, j, pre, isolated]

    def score(fields):
        observed, _ = p.observe(tuple(fields), q, law, act, bit)
        return g.margin(observed, r)

    def words():
        return score((word(values, 0, policy), word(values, 1, policy), *end))

    if kind in RAW:
        plain = kind == "tri"
        return result(
            score(values[kind]),
            3 if RAW[kind] else 0,
            2 if plain else pre,
            RAW[kind],
            0 if plain else 2,
            4,
        )
    if kind == "uncut":
        return result(words(), 0, 2, 0, 0, 4)

    # The two end swaps keep the original inspection. A changed ending
    # cannot trigger a different command replacement or remove one.
    finish = tuple(values["lin4"][2:]) if kind in SWAPS and unknown else end
    constant = g.answer(end[0]) == g.answer(end[1])
    lo, hi = bounds(j, seen[j], end, r)
    if constant or g.answer(lo) == g.answer(hi):
        actual = words()
        proxy = [0.5, 0.5, *end]
        if not constant:
            proxy[j] = first[j]
        prob = score(proxy)
        if g.answer(prob) != g.answer(actual):
            raise ArithmeticError("decision certificate failed")
        if kind in SWAPS:
            return result(score((*first[:2], *finish)), 0, 2, 0, 0, int(not constant))
        return result(prob, 0, pre, 0, 0, int(not constant))
    if kind in WORDS or (kind == "hybrid" and not any(values["unknown"][:2])):
        if kind == "endSwap":
            return result(score((*first[:2], *finish)), 0, 2, 0, 0, 2)
        return result(words(), 0, 2, 0, 0, 2)
    if kind == "hybrid":
        return result(score((*values["lin4"][:2], *end)), 3, pre, 5, 2, 3)
    if kind in DIRECT:
        name, depth = DIRECT[kind]
        read = values[name]
        code = 3 if depth else 0
    else:
        source = role ^ int(kind in ("opposite", "fullOpposite"))
        name = PATHS[kind]
        read = values[name][source]
        depth = 3 if name == "residual" else 1
        code = 3 if name in ("removed", "late") else source + 1
    fields = [*read[:2], *finish]
    fields[j] = first[j]
    return result(score(fields), code, pre, depth, 1, 3)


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
        act, pre = action(kind, first, order, ctx, cal, z, q)
        record["early"].append(answer(passive))
        record["action"].append(act)
        scores.append(passive)
        detail = []
        for k in ("post", "bits", "route"):
            record[k].append([])
        for bit in (0, 1):
            observed, r = p.observe(first, q, law, act, bit)
            shallow = g.margin(observed, r)
            prob, code, reads = decide(values, kind, cal, first, q, law, act, bit, pre)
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

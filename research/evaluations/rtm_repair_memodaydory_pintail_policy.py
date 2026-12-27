"""PINTAIL. Plan one probe before decoding the remaining command.

Post-probe exits preserve a fixed first probability and a fixed ending.
They do not certify agreement with a different reader of those fields.
"""

from functools import lru_cache

import rtm_repair_memodaydory_goldeneye_policy as g
import rtm_repair_memodaydory_pochard_policy as p
from rtm_repair_memodaydory_dowitcher_policy import bucket
from rtm_repair_memodaydory_dowitcher_policy import calibration as frequencies

RAW = {
    "tri": 0,
    "lex": 0,
    "linear": 0,
    "emb": 0,
    "position": 0,
    "lowrank": 0,
    "project": 0,
    "l0": 1,
    "l1": 2,
    "l2": 3,
    "l4": 5,
    "lin0": 1,
    "lin2": 3,
    "lin4": 5,
}
ROUTES = {
    "internal": ("written", 1),
    "full": ("native", 3),
    "hidden": ("mlp", 2),
    "off0": ("off0", 1),
    "opposite": ("written", 1),
    "removed": ("removed", 3),
    "fullOpposite": ("native", 3),
    "output": ("output", 3),
    "adaptive0": ("l0", 1),
    "adaptive1": ("l1", 2),
    "adaptive2": ("l2", 3),
    "adaptive4": ("lin4", 5),
    "adaptiveProduct": ("project", 0),
}
BOTH = ("both", "bothDirect")


def adjusted(x, j, cal):
    return (x + cal[4 * j + bucket(x)]) / 2


def calibration(rows, truth):
    freq = tuple(x for line in frequencies(rows, truth) for x in line)
    result = list(freq)
    distributions = []
    for j in (0, 1):
        probs = [adjusted(v[j], j, freq) for v in rows]
        threshold = 1.0
        for t in (0.5, 0.625, 0.75, 0.875, 1.0):
            kept = [
                int(g.answer(x) == label[j])
                for x, label in zip(probs, truth, strict=True)
                if max(x, 1 - x) >= t
            ]
            if len(kept) >= 16 and 20 * sum(kept) >= 19 * len(kept):
                threshold = t
                break
        result.append(threshold)
        distributions.extend(probs)
    return tuple(result + distributions)


def bounds(j, x, end, q):
    parts = [0.0, 0.0, *end]
    parts[j] = x
    a = g.margin(parts, q)
    parts[1 - j] = 1.0
    b = g.margin(parts, q)
    return a, b


@lru_cache(maxsize=8192)
def capacities(end, q, cal):
    """Training-only predicted exit counts, before observing a command."""
    n = (len(cal) - 10) // 2
    return tuple(
        sum(
            g.answer(a) == g.answer(b)
            for a, b in (
                bounds(j, x, end, q) for x in cal[10 + j * n : 10 + (j + 1) * n]
            )
        )
        for j in (0, 1)
    )


def prepare(values, q, cal, kind):
    end = tuple(values["lin4" if values["unknown"][2] else "tri"][2:])
    cmd = [0.5, 0.5]
    if kind in BOTH:
        order = (0, 1)
    elif g.answer(end[0]) == g.answer(end[1]):
        order = ()
    else:
        a, b = capacities(end, q, cal)
        x, y = values["lengths"]
        if min(x, y) <= 0:
            raise ValueError("Empty command")
        first = (
            g.answer(q) if kind == "likely" or b * x == a * y else int(b * x > a * y)
        )
        order = (first,)
    for j in order:
        cmd[j] = adjusted(values["tri"][j], j, cal)
    return (*cmd, *end), order


def decide(values, kind, cal, order, first, q, law, act, bit):
    seen, r = p.observe(first, q, law, act, bit)
    role = g.answer(r)
    end = first[2:]
    end_depth = 5 if values["unknown"][2] else 0
    length = len(order)
    index = order[0] if length == 1 else -1
    fold = kind == "fold"

    def result(prob, code, words, depth, heads, reason):
        # A post-write suffix cannot reuse the ending's unaltered suffix.
        fork = max(0, depth - 1) if end_depth and code in (1, 2) else 0
        layers = max(depth, end_depth) + fork
        return prob, code, [words, layers, heads, reason, index]

    def score(fields):
        fresh, _ = p.observe(tuple(fields), q, law, act, bit)
        return g.margin(fresh, r, fold)

    if kind in RAW:
        return result(
            score(values[kind]),
            3 if RAW[kind] else 0,
            2 if kind == "tri" else length,
            RAW[kind],
            0 if kind == "tri" else 2,
            4,
        )
    if kind == "mixed":
        fields = tuple(adjusted(values["tri"][j], j, cal) for j in (0, 1)) + end
        return result(score(fields), 0, 2, 0, 0, 4)
    if kind in BOTH:
        if kind == "bothDirect" or g.answer(end[0]) == g.answer(end[1]):
            return result(g.margin(seen, r), 0, 2, 0, 0, 4)
        uncertain = any(
            values["unknown"][j] or max(seen[j], 1 - seen[j]) < cal[8 + j]
            for j in (0, 1)
        )
    else:
        if not order:
            if g.answer(end[0]) != g.answer(end[1]):
                raise ArithmeticError("Zero read exit cannot be certified")
            prob = g.margin(seen, r, fold)
            if g.answer(prob) != g.answer(end[0]):
                raise ArithmeticError("Invalid zero read")
            return result(prob, 0, 0, 0, 0, 0)
        j = index
        a, b = bounds(j, seen[j], end, r)
        if g.answer(a) == g.answer(b):
            prob = g.margin(seen, r, fold)
            # Audit only. Never use a withheld value to choose a branch.
            reference = list(first)
            reference[1 - j] = adjusted(values["tri"][1 - j], 1 - j, cal)
            if g.answer(a) != g.answer(prob) or g.answer(prob) != g.answer(
                score(reference)
            ):
                raise ArithmeticError("Invalid one read")
            return result(prob, 0, 1, 0, 0, 1)
        uncertain = any(values["unknown"][:2]) or max(seen[j], 1 - seen[j]) < cal[8 + j]
    if not uncertain or kind == "finish":
        rest = tuple(adjusted(values["tri"][j], j, cal) for j in (0, 1)) + end
        return result(score(rest), 0, 2, 0, 0, 2)
    field, depth = ROUTES.get(kind, ("written", 1))
    if kind not in ROUTES and kind not in ("fold", "likely", "stop", "alwaysS", "both"):
        raise ValueError("Unsupported method")
    source = role ^ int(kind in ("opposite", "fullOpposite"))
    path = values[field]
    if field in ("written", "native", "mlp", "off0", "removed", "output"):
        path = path[source]
    code = source + 1 if field in ("written", "native", "mlp") else (3 if depth else 0)
    return result(score((*path[:2], *end)), code, length, depth, 2, 3)


def compile_one(values, ctx, kind, cal):
    first, _ = prepare(values, ctx.q, cal, kind)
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
        first, order = prepare(values, q, cal, kind)
        passive = g.margin(first, q)
        act = p.choose(
            first, q, law, kind if kind in ("stop", "alwaysS") else "internal"
        )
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

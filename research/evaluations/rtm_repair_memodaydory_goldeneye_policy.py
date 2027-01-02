"""GOLDENEYE. Estimate the value of a check separately from a deeper pass.

Only training cases supply true parts or reference frequencies for fitting.
For validation all possible actions and decisions are compiled before any
current signal arrives. A policy uses its own primary signal and reply.
"""

from typing import NamedTuple

import rtm_repair_memodaydory_pochard_policy as p

SIMPLE = ("emb", "linear", "l0", "l2", "l4")
FEATURES = (
    "emb",
    "linear",
    "l0",
    "l2",
    "l4",
    "native",
    "written",
    "mlp",
    "output",
    "removed",
)


class Context(NamedTuple):
    q: float
    channel: tuple
    reference: tuple
    sign: int


def partition(law):
    gap = law[1] - law[0]
    return 2 * int(abs(gap) >= 0.5) + int(gap < 0)


def levels(action, prob):
    conf = max(prob, 1 - prob)
    if conf >= 15 / 16:
        return -1
    return 3 * min(2, action) + int(conf >= 5 / 8) + int(conf >= 3 / 4)


def answer(prob):
    return int(prob > 0.5 + p.TOL)


def margin(parts, q, fold=False):
    x, y = p.outcomes(parts)
    return x + q * (y - x) if fold else p.weighted((x, y), q)


def no_source(x, q, law):
    cmd = p.choose(x, q, law, "alwaysCmd")
    return cmd if p.value(x, q, law, cmd) > p.value(x, q, law, 0) + p.TOL else 0


def initial(values, kind):
    key = "linear" if kind == "linWrite" else kind if kind in SIMPLE else "emb"
    return tuple(values[key])


def channel(ctx, kind):
    if kind == "reference":
        return ctx.reference
    if kind == "positive":
        return p.POSITIVE
    return ctx.channel


def select(parts, q, law, kind, permitted):
    if kind == "noSource":
        return no_source(parts, q, law)
    action = p.choose(parts, q, law, kind)
    if (
        action == 1
        and kind not in ("ungated", "alwaysS", "alwaysBest")
        and not permitted[partition(law)]
    ):
        return no_source(parts, q, law)
    return action


def upgrade(values, parts, role, kind):
    if kind in ("direct0", "direct2"):
        return tuple(values["l" + kind[-1]]), 3
    route = 1 - role if kind == "opposite" else role
    name = kind if kind in ("mlp", "written", "removed", "output") else "native"
    fresh = values[name][route]
    mixed = list(parts)
    for j, v in zip((role, 2, 3), fresh, strict=True):
        mixed[j] = (parts[j] + v) / 2
    return tuple(mixed), (3 if kind in ("removed", "output") else route + 1)


def early(parts, q, law, k, z):
    x, r = p.observe(parts, q, law, k, z)
    return margin(x, r), int(r > 0.5 + p.TOL)


def late(values, parts, q, law, k, z, role, kind):
    changed, code = upgrade(values, parts, role, kind)
    x, r = p.observe(changed, q, law, k, z)
    return margin(x, r, kind == "fold"), code


def compile_one(values, ctx, kind, allow, more):
    parts, law = initial(values, kind), channel(ctx, kind)
    start = margin(parts, ctx.q)

    def decide(v):
        return answer(v) ^ ctx.sign

    record = {
        "base": decide(start),
        "early": [],
        "action": [],
        "bits": [],
        "route": [],
        "post": [],
    }
    scores = [start]
    for signal in (0, 1):
        q = p.posterior(ctx.q, signal, p.PASSIVE)
        passive = margin(parts, q)
        action = select(parts, q, law, kind, allow)
        record["early"].append(decide(passive))
        record["action"].append(action)
        scores.append(passive)
        after, posts, codes = [], [], []
        for bit in (0, 1):
            shallow, role = early(parts, q, law, action, bit)
            idx = levels(action, shallow)
            if kind in SIMPLE:
                prob, code = shallow, (0 if kind in ("emb", "linear") else 3)
            elif kind == "full" or (idx >= 0 and more[idx]):
                prob, code = late(values, parts, q, law, action, bit, role, kind)
            else:
                prob, code = shallow, 0
            posts.append(decide(shallow))
            after.append(decide(prob))
            codes.append(code)
            scores.extend((shallow, prob))
        record["post"].append(posts)
        record["bits"].append(after)
        record["route"].append(codes)
    return record, scores


def masses(true_parts, ctx, signal, action):
    """Joint training probability of the passive bit, active reply and clean target.

    'true_parts' are training-only command and finish endpoint bits. The
    reference channel is the generating law, distinct from the estimate
    used for choosing and interpreting observations.
    """
    cells = [[0.0, 0.0], [0.0, 0.0]]
    for r, prior in enumerate((1 - ctx.q, ctx.q)):
        passive = p.PASSIVE[r]
        mass = prior * (passive if signal else 1 - passive)
        positive = (
            0.0,
            ctx.reference[r],
            p.COMMAND[true_parts[0]],
            p.COMMAND[true_parts[1]],
        )[action]
        target = true_parts[2 + true_parts[r]]
        for reply, w in enumerate((1 - positive, positive)):
            cells[reply][target] += mass * w
    return cells


def expected(parts, true_parts, ctx, signal, q, action):
    law = ctx.channel
    score = 0.0
    for bit, row in enumerate(masses(true_parts, ctx, signal, action)):
        prob, _ = early(parts, q, law, action, bit)
        score += row[answer(prob)] - int(action != 0) * p.COST * sum(row)
    return score


def permission(examples, key):
    """Expected gain over best admissible fallback, estimated on OOF cases."""
    gain = [0.0] * 4
    for values, truth, ctx in examples:
        parts = initial(values, key)
        law = ctx.channel
        for signal in (0, 1):
            q = p.posterior(ctx.q, signal, p.PASSIVE)
            if p.choose(parts, q, law) != 1:
                continue
            fallback = no_source(parts, q, law)
            gain[partition(law)] += expected(
                parts, truth, ctx, signal, q, 1
            ) - expected(parts, truth, ctx, signal, q, fallback)
    return gain


def downstream(examples, kind, allow):
    """Record disjoint expected gains and losses without validation labels."""
    fixes = [0.0] * 9
    losses = [0.0] * 9
    for values, truth, ctx in examples:
        parts = initial(values, kind)
        law = ctx.channel
        for signal in (0, 1):
            q = p.posterior(ctx.q, signal, p.PASSIVE)
            action = select(parts, q, law, kind, allow)
            for bit, row in enumerate(masses(truth, ctx, signal, action)):
                if not sum(row):
                    continue
                prob, role = early(parts, q, law, action, bit)
                index = levels(action, prob)
                if index < 0:
                    continue
                new, _ = late(values, parts, q, law, action, bit, role, kind)
                if answer(prob) != answer(new):
                    fixes[index] += row[answer(new)]
                    losses[index] += row[answer(prob)]
    return fixes, losses


def rule_key(kind):
    return (
        "linear"
        if kind in ("linear", "linWrite")
        else kind
        if kind in SIMPLE
        else "emb"
    )


def train(examples):
    stats = {}
    permits = {}
    for name in SIMPLE:
        gain = permission(examples, name)
        stats["gain_" + name] = gain
        permits[name] = [v > p.TOL for v in gain]
    more = {}
    for kind in (
        "internal",
        "linWrite",
        "written",
        "mlp",
        "output",
        "direct0",
        "direct2",
    ):
        fixes, losses = downstream(examples, kind, permits[rule_key(kind)])
        stats["fix_" + kind] = fixes
        stats["loss_" + kind] = losses
        more[kind] = [a - b > p.TOL for a, b in zip(fixes, losses, strict=True)]
    return permits, more, stats

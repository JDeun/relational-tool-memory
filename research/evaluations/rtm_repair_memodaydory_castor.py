"""CASTOR. Price adaptive probes of an already stored, corrupted history."""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_rigel as r
from rtm_repair_memodaydory_rigel import l, n, s, z

MICRO = 1_000_000
PRICES = (0, 1, 5, 20, 100, 500)
METHODS = ("optimal", "myopic", "none", "all")


class Plan(NamedTuple):
    # Net in micro-units times (128 * book.mass), all fields mass weighted.
    net: int
    reads: int
    correct: int
    hits: int
    checks: int
    audit: int

    def key(self):
        return self.net, -self.reads


def combine(left, right, reads, fee):
    return Plan(
        left.net + right.net - fee * reads,
        left.reads + right.reads + reads,
        left.correct + right.correct,
        left.hits + right.hits,
        left.checks + right.checks,
        left.audit + right.audit,
    )


def leaf(book, u, d):
    line = book.raw(Q(u, u + d))
    h, c, a, v = (u * line[k] + d * line[k + 4] for k in range(4))
    return Plan(MICRO * v, 0, max(u, d), h, c, a)


def compile_roots(book, labels, pairs, edit, prices):
    """Return decisions keyed by the observed cell and price for this edit."""
    size = len(labels)
    flags = r.flags(size)
    if edit not in flags or size != len(pairs):
        raise ValueError("incompatible edit or word support")
    # Each pool is a set of possible stored words, not of true words.
    cuts = tuple(sum(1 << y for y in range(size) if y & flag) for flag in flags)
    cells = r.groups(labels)

    @cache
    def truth(pool):
        u = d = 0
        while pool:
            bit = pool & -pool
            x = (bit.bit_length() - 1) ^ edit
            a, b = pairs[x]
            u += a
            d += b
            pool ^= bit
        return u, d

    @cache
    def stop(pool):
        return leaf(book, *truth(pool))

    @cache
    def splits(pool):
        return tuple((pool ^ hi, hi) for ones in cuts if 0 < (hi := pool & ones) < pool)

    out = {}
    for price in prices:
        if price < 0:
            raise ValueError("negative price")
        fee = 128 * book.mass * price

        @cache
        def solve(pool, fee=fee):
            """Best and myopic plans, best immediate gain and chosen first gain."""
            skip = stop(pool)
            count = sum(truth(pool))
            opt = greedy = skip
            best_gain = None
            first_gain = None
            for left, right in splits(pool):
                a, b = solve(left), solve(right)
                gain = stop(left).net + stop(right).net - fee * count - skip.net
                trial = combine(a[0], b[0], count, fee)
                if trial.key() > opt.key():
                    opt = trial
                    first_gain = gain
                # Myopic selection ignores future net, then repeats on each child.
                if best_gain is None or gain > best_gain:
                    best_gain = gain
                    if gain > 0:
                        greedy = combine(a[1], b[1], count, fee)
            if opt.key() < greedy.key() or greedy.net < skip.net:
                raise ArithmeticError("inconsistent continuation")
            return opt, greedy, best_gain, first_gain

        for cell, pool in cells.items():
            out[cell, price] = (sum(truth(pool)), stop(pool), *solve(pool))
        solve.cache_clear()
    return out


def metrics(plan, mass, scale, price):
    denom = scale * mass
    if (
        plan.net
        != MICRO * (plan.hits - plan.checks - plan.audit - denom)
        - 128 * scale * price * plan.reads
    ):
        raise ArithmeticError("incorrect charges")
    return {
        "net": Q(plan.net, MICRO * 128 * denom),
        "reads": Q(plan.reads, mass),
        "accuracy": Q(plan.correct, mass),
        "H": Q(plan.hits, 128 * denom),
        "checks": Q(plan.checks, denom),
        "audit": Q(plan.audit, denom),
    }


def evaluate(book, labels, pairs, prices):
    edits = r.flags(len(labels))
    total = sum(u + d for u, d in pairs)
    mass = len(edits) * total
    roots = [compile_roots(book, labels, pairs, edit, prices) for edit in edits]
    full = Plan(0, 0, 0, 0, 0, 0)
    for u, d in pairs:
        full = combine(full, leaf(book, u, d), 0, 0)
    rows = []
    for price in prices:
        plans = {key: Plan(0, 0, 0, 0, 0, 0) for key in METHODS[:-1]}
        counts = Counter()
        first = None
        for pos, group in enumerate(roots, 1):
            for cell in sorted(set(labels)):
                count, skip, opt, greedy, immediate, chosen = group[cell, price]
                counts["mass"] += count
                for key, plan in (("none", skip), ("optimal", opt), ("myopic", greedy)):
                    plans[key] = combine(plans[key], plan, 0, 0)
                if opt.net > skip.net:
                    counts["start"] += count
                    if chosen < 0:
                        counts["negative"] += count
                    if immediate <= 0:
                        counts["delayed"] += count
                        counts["inputs"] += 1
                        if immediate < 0:
                            counts["strict"] += count
                        if first is None:
                            denom = 128 * book.mass * count
                            first = {
                                "position": pos,
                                "cell": cell,
                                "best_next_gain_micro": Q(immediate, denom),
                                "optimal_gain_micro": Q(opt.net - skip.net, denom),
                            }
        if counts["mass"] != mass:
            raise ArithmeticError("missing roots")
        result = {k: metrics(plan, mass, book.mass, price) for k, plan in plans.items()}
        paid = combine(
            full, Plan(0, 0, 0, 0, 0, 0), len(edits) * total, 128 * book.mass * price
        )
        result["all"] = metrics(paid, total, book.mass, price)
        if result["optimal"]["net"] < result["all"]["net"]:
            raise ArithmeticError("full probe policy beats optimum")
        rows.append(
            {
                "price_micro": price,
                **result,
                "start_mass": Q(counts["start"], mass),
                "negative_first_mass": Q(counts["negative"], mass),
                "delayed_mass": Q(counts["delayed"], mass),
                "strict_delayed_mass": Q(counts["strict"], mass),
                "delayed_inputs": counts["inputs"],
                "witness": first,
            }
        )
    return rows


def study():
    book = z.compile_book()
    table = s.make_table(book, z.RATES, n.STEPS, 8, True)
    law = list(l.population(z.RATES, n.STEPS))
    labels = [table.lookup(bits) for bits, _, _ in law]
    pairs = [(u, d) for _, u, d in law]
    if sum(u + d for u, d in pairs) != 2 * len(z.RATES) * n.SCALE**n.STEPS:
        raise ArithmeticError("population")
    return {
        "rows": evaluate(book, labels, pairs, PRICES),
        "common_cost": Q(n.STEPS, 128),
        "roots": len(set(labels)) * n.STEPS,
        "units": "Per corrected request. Net subtracts probe costs in addition to reports, source and natural checks. Eight calibration costs are common and excluded.",
        "delay": "Delayed = a strict continuation gain with no strictly profitable single bit. Strict delayed = every informative single bit loses. Negative first = the optimal first bit loses in isolation.",
        "ties": "Prefer fewer expected reads, then oldest. Myopic ties use only the immediate move and stop at zero gain. Cause ties favor U.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))

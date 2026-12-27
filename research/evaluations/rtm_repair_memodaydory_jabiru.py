"""JABIRU. Paid calibration, signed transfer and a one-time regime reversal.

R is fresh and fair in every episode. A historical pair contributes only
the event R == S. The terminal decision is made before the new S, whose
orientation may be learned but whose answer is never shared. In the second
environment, buying pair two triggers the reversal immediately before that
pair. A policy stopping after one pair never triggers it.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

READ = Q(1, 32)
HALF = Q(1, 2)


class Value(NamedTuple):
    hit: Q
    read: Q
    pairs: Q

    def net(self, fee):
        return self.hit - READ * self.read - fee * self.pairs


def terminal(p, force=False):
    matched = (1 + 6 * p) / 8
    hit = max(matched, 1 - matched)
    if not force and hit - READ <= HALF:
        return "skip", Value(HALF, Q(), Q())
    return ("follow" if matched >= HALF else "invert"), Value(hit, Q(1), Q())


def update(p, done, flip):
    """Predict the next purchased pair, then filter on agreement."""
    prior = 1 - p if flip and done == 1 else p
    matched = (1 + 6 * prior) / 8
    return (
        (1 - matched, prior / (8 * (1 - matched))),
        (matched, 7 * prior / (8 * matched)),
    )


def combine(branches):
    a, b = branches
    return Value(
        *(
            a[0] * x + b[0] * y + int(j == 2)
            for j, (x, y) in enumerate(zip(a[1], b[1], strict=True))
        )
    )


@cache
def solve(p, fee, left, done=0, flip=False, fixed=False):
    stop = terminal(p)
    if not left:
        return stop
    buy = combine(
        [
            (prob, solve(q, fee, left - 1, done + 1, flip, fixed)[1])
            for prob, q in update(p, done, flip)
        ]
    )
    return ("calibrate", buy) if fixed or buy.net(fee) > stop[1].net(fee) else stop


@cache
def unaware(belief, actual, fee, left, done=0):
    """Stationary decision model replayed under purchase-triggered reversal."""
    action, v = solve(belief, fee, left, done)
    if action == "skip":
        return v
    if action != "calibrate":
        rate = (1 + 6 * actual) / 8
        return Value(rate if action == "follow" else 1 - rate, Q(1), Q())
    return combine(
        [
            (prob, unaware(q, r, fee, left - 1, done + 1))
            for (_, q), (prob, r) in zip(
                update(belief, done, False), update(actual, done, True), strict=True
            )
        ]
    )


@cache
def paths(n, flip):
    """All 4**n raw pair streams, grouped by their sufficient binary history.

    Each independent R contributes one factor 1/2. Conditional on initial
    sign, each pair has mass 1/16 or 7/16. Aggregate integer numerators
    for each sign separately, without filtering.
    """
    result = {}
    for stream in product(range(4), repeat=n):
        h = tuple(int(x in (0, 3)) for x in stream)
        positives = sum(bit ^ int(flip and i >= 1) for i, bit in enumerate(h))
        row = result.setdefault(h, [0, 0, 0])
        row[0] += 7**positives
        row[1] += 7 ** (n - positives)
        row[2] += 1
    if any(sum(row[j] for row in result.values()) != 16**n for j in (0, 1)):
        raise ArithmeticError("incomplete pair enumeration")
    return result


def hits(action, pos, neg):
    if action == "skip":
        return 4 * (pos + neg)
    return 7 * pos + neg if action == "follow" else pos + 7 * neg


def direct(p, fee, limit, model=False, truth=False, fixed=False):
    """Sum exact terminal histories without extending stopped branches."""
    initial = terminal(p)[0]
    den = p.denominator * 16**limit
    success = reads = pairs = mass = raw = 0
    active = {()}
    audit = Counter()
    example = None
    for d in range(limit + 1):
        children = set()
        for h in sorted(active):
            # Recover the belief for the chosen policy from its full likelihood.
            aa, bb, _ = paths(d, model)[h]
            a, b = aa * p.numerator, bb * (p.denominator - p.numerator)
            if model and d >= 2:
                a, b = b, a
            decision = solve(Q(a, a + b), fee, limit - d, d, model, fixed)[0]
            if decision == "calibrate":
                children.update((h + (0,), h + (1,)))
                continue
            aa, bb, count = paths(d, truth)[h]
            raw += count
            scale = 16 ** (limit - d)
            pos = aa * p.numerator * scale
            neg = bb * (p.denominator - p.numerator) * scale
            # No-calibration baseline never triggers the environment change.
            baseline = hits(initial, pos, neg)
            if truth and d >= 2:
                pos, neg = neg, pos
            w = pos + neg
            hit = hits(decision, pos, neg)
            mass += w
            success += hit
            reads += w * int(decision != "skip")
            pairs += w * d
            if not d:
                continue
            for key, applies in (
                ("opposes_prior", p != HALF and h[0] != int(p > HALF)),
                ("opposes_first", len(set(h)) == 2),
                ("bought_second", d >= 2),
            ):
                if not applies:
                    continue
                diff = Q(hit - baseline, 8 * den) - Q(w, den) * (
                    fee * d + READ * (int(decision != "skip") - int(initial != "skip"))
                )
                audit[key + "_mass"] += Q(w, den)
                audit[key + "_" + decision + "_mass"] += Q(w, den)
                if key == "opposes_prior":
                    audit["opposes_prior_bought_second_mass"] += Q(w * int(d >= 2), den)
                audit[key + "_net_change"] += diff
                audit[key + "_loss"] += max(Q(), -diff)
                if diff < 0:
                    audit[key + "_losing_mass"] += Q(w, den)
                if diff < 0 and key != "bought_second" and example is None:
                    example = {
                        "event": key,
                        "agreements": h,
                        "action": decision,
                        "probability": str(Q(w, den)),
                        "conditional_net_change": str(diff * den / w),
                    }
        active = children
    if mass != den or active:
        raise ArithmeticError("missing terminal histories")
    return Value(Q(success, 8 * den), Q(reads, den), Q(pairs, den)), raw, audit, example


def show(v, fee):
    return {
        "hit": str(v.hit),
        "reads": str(v.read),
        "calibrations": str(v.pairs),
        "cost": str(READ * v.read + fee * v.pairs),
        "net": str(v.net(fee)),
    }


def encoded(row):
    return {k: str(v) if isinstance(v, Q) else v for k, v in row.items()}


def grid(fee):
    checks = Counter()
    sums = {}
    events = {}
    examples = {}
    budgets = []
    for n in range(6):
        stats = Counter()
        for k in range(17):
            p = Q(k, 16)
            checks["contexts"] += 1
            results = {
                "skip": Value(HALF, Q(), Q()),
                "read": terminal(p, True)[1],
                "no_calibration": terminal(p)[1],
            }
            for label, flip in (("stable", False), ("changed", True)):
                for fixed in (False, True):
                    name = label + ("_exact_n" if fixed else "_adaptive")
                    action, v = solve(p, fee, n, 0, flip, fixed)
                    exact, raw, audit, example = direct(p, fee, n, flip, flip, fixed)
                    if exact != v:
                        raise ArithmeticError(
                            "full path sum differs from dynamic policy"
                        )
                    checks["verified_values"] += 1
                    checks["terminal_pair_streams"] += raw
                    if not fixed:
                        results[name] = v
                        events.setdefault(name, Counter()).update(audit)
                        stats[label + "_" + action] += 1
                        if example and name not in examples:
                            examples[name] = {"p": str(p), "budget": n, **example}
                # A fixed count is chosen before any reports, ties use fewer.
                fixed = max(
                    (solve(p, fee, i, 0, flip, True)[1] for i in range(n + 1)),
                    key=lambda v: v.net(fee),
                )
                results[label + "_best_fixed"] = fixed
                gap = results[label + "_adaptive"].net(fee) - fixed.net(fee)
                if gap < 0 or fixed.net(fee) < results["no_calibration"].net(fee):
                    raise ArithmeticError("policy set ordering")
                stats[label + "_strict_fixed"] += int(gap > 0)
                stats[label + "_gain_over_fixed"] += gap
                stats[label + "_gain_over_no_calibration"] += results[
                    label + "_adaptive"
                ].net(fee) - results["no_calibration"].net(fee)
            actual = unaware(p, p, fee, n)
            verified, raw, audit, example = direct(p, fee, n, False, True)
            if verified != actual:
                raise ArithmeticError("incorrect reversal replay")
            checks["verified_values"] += 1
            checks["terminal_pair_streams"] += raw
            results["changed_unaware"] = actual
            events.setdefault("changed_unaware", Counter()).update(audit)
            if example and "changed_unaware" not in examples:
                examples["changed_unaware"] = {"p": str(p), "budget": n, **example}
            loss = results["changed_adaptive"].net(fee) - actual.net(fee)
            if loss < 0:
                raise ArithmeticError("unaware exceeds optimum")
            stats["unaware_regret"] += loss
            stats["unaware_suboptimal"] += int(loss > 0)
            stats["unaware_below_no_calibration"] += int(
                actual.net(fee) < results["no_calibration"].net(fee)
            )
            if loss > 0 and "regime_loss" not in examples:
                examples["regime_loss"] = {
                    "p": str(p),
                    "budget": n,
                    "regret": str(loss),
                    "policies": {name: show(v, fee) for name, v in results.items()},
                }
            for name, v in results.items():
                row = sums.setdefault(name, Counter())
                row.update(
                    {
                        "hit": v.hit,
                        "reads": v.read,
                        "calibrations": v.pairs,
                        "cost": READ * v.read + fee * v.pairs,
                        "net": v.net(fee),
                    }
                )
        budgets.append({"budget": n, "sums": encoded(stats)})
    return {
        "calibration_fee": str(fee),
        "checks": checks,
        "by_budget": budgets,
        "policy_sums": {k: encoded(v) for k, v in sums.items()},
        "event_sums_vs_no_calibration": {k: encoded(v) for k, v in events.items()},
        "examples": examples,
    }


def study():
    return {
        "study": "JABIRU",
        "read_cost": str(READ),
        "grids": [grid(Q(1, d)) for d in (64, 16, 8)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))

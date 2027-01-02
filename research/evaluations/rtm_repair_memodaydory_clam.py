"""CLAM. Value exploration when only the chosen action's final hit is observed."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import gcd
from typing import NamedTuple

SIGNS = (-1, 1)
# Python max takes the first tie, so prefer positive a, then positive v.
ACTIONS = tuple(product((1, -1), repeat=2))
PRIORS = (Q(1, 2), Q(21, 32), Q(3, 4), Q(7, 8))


def label(action):
    return "".join("+" if j == 1 else "-" for j in action)


def branches(weights, x, action):
    """Integer masses of the posterior branches with the common /32 omitted."""
    a, v = action
    left, right = weights
    k = v * (2 + a * x)
    hit = (left * (23 + k), right * (23 + a * k))
    miss = (left * (9 - k), right * (9 - a * k))
    return hit, miss


class Choice(NamedTuple):
    action: tuple
    immediate: int
    future: int
    greedy_future: int

    @property
    def best(self):
        return self.immediate + self.future


def select(options):
    return max(options, key=lambda z: z.best), max(options, key=lambda z: z.immediate)


def scaled(h, weights):
    # Values are homogeneous in the two masses. Reuse proportional posteriors.
    f = gcd(*weights)
    dynamic, greedy = values(h, tuple(w // f for w in weights))
    return f * dynamic, f * greedy


def options(h, weights, x):
    """A fixed x has denominator sum(weights)*32*64**(h-1)."""
    result = []
    for action in ACTIONS:
        hit, miss = branches(weights, x, action)
        hit_d, hit_g = scaled(h - 1, hit)
        miss_d, miss_g = scaled(h - 1, miss)
        result.append(
            Choice(action, sum(hit) * 64 ** (h - 1), hit_d + miss_d, hit_g + miss_g)
        )
    return result


@cache
def values(h, weights):
    """Return the two policy values multiplied by sum(weights)*64**h."""
    if h == 0:
        return 0, 0
    opt = greedy = 0
    for x in SIGNS:
        best, now = select(options(h, weights, x))
        opt += best.best
        greedy += now.immediate + now.greedy_future
    return opt, greedy


def diagnostic(h, weights, x):
    seq = options(h, weights, x)
    opt, now = select(seq)
    denom = sum(weights) * 32 * 64 ** (h - 1)
    loss = Q(now.immediate - opt.immediate, denom)
    # For the value of changing this action alone, continue optimally on
    # both sides. The remaining gain comes from later policy differences.
    future = Q(opt.future - now.future, denom)
    later = Q(now.future - now.greedy_future, denom)
    total = Q(opt.best - now.immediate - now.greedy_future, denom)
    if total != future - loss + later or not (future >= loss >= 0 and later >= 0):
        raise ArithmeticError("inconsistent opportunity costs")
    return {
        "optimal": label(opt.action),
        "greedy": label(now.action),
        "optimal_ties": [label(o.action) for o in seq if o.best == opt.best],
        "greedy_ties": [label(o.action) for o in seq if o.immediate == now.immediate],
        "now_loss": str(loss),
        "future_gain": str(future),
        "first_gain": str(future - loss),
        "later_gain": str(later),
        "total_gain": str(total),
    }


def first_sacrifice(h, weights):
    """Shortest positive-mass prefix reaching a strict loss on the optimal path."""
    active = {weights: []}
    for left in range(h, 0, -1):
        following = {}
        for pair, history in active.items():
            for x in SIGNS:
                best, now = select(options(left, pair, x))
                if best.immediate < now.immediate:
                    return {
                        "prefix": history,
                        "p0": str(Q(pair[0], sum(pair))),
                        "x": x,
                        "remaining": left,
                        **diagnostic(left, pair, x),
                    }
                for outcome, w in zip(
                    ("hit", "miss"), branches(pair, x, best.action), strict=True
                ):
                    f = gcd(*w)
                    following.setdefault(
                        tuple(z // f for z in w),
                        history + [[x, label(best.action), outcome]],
                    )
        active = following
    return None


def study(p):
    weights = (p.numerator, p.denominator - p.numerator)
    runs = []
    witness = None
    for h in range(1, 9):
        d, g = scaled(h, weights)
        den = sum(weights) * 64**h
        if not 0 <= g <= d <= den * h:
            raise ArithmeticError("invalid value order")
        by_x = {str(x): diagnostic(h, weights, x) for x in SIGNS}
        gain = Q(d - g, den)
        if sum(Q(row["total_gain"]) for row in by_x.values()) / 2 != gain:
            raise ArithmeticError("conditional gain mismatch")
        if witness is None:
            seen = first_sacrifice(h, weights)
            if seen is not None:
                witness = {"h": h, **seen}
        runs.append(
            {
                "h": h,
                "optimal": str(Q(d, den)),
                "greedy": str(Q(g, den)),
                "gain": str(gain),
                "by_x": by_x,
            }
        )

    def earliest(test):
        return next((r["h"] for r in runs if test(r)), None)

    return {
        "first_gain": earliest(lambda r: Q(r["gain"]) > 0),
        "first_action_difference": {
            str(x): earliest(
                lambda r, x=x: (
                    r["by_x"][str(x)]["optimal"] != r["by_x"][str(x)]["greedy"]
                )
            )
            for x in SIGNS
        },
        "first_root_loss": earliest(
            lambda r: any(Q(v["now_loss"]) > 0 for v in r["by_x"].values())
        ),
        "first_reachable_loss": witness,
        "runs": runs,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"action_order": ["a", "v"], "priors": {str(p): study(p) for p in PRIORS}},
            sort_keys=True,
            separators=(",", ":"),
        )
    )

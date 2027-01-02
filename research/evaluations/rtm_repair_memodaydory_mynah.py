"""MYNAH. Finite logged histories with occasional independent source audits."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, fsum

import rtm_repair_memodaydory_spinebill as s

OBS = tuple(product((-3, -1, 1, 3), repeat=2))  # posterior command means in quarters
HIT_DEN = len(OBS) * 512
LAWS = ("symmetric", "constant", "difference", "product")
POLICIES = ("visible", "random", "ipw", "restored")


def histories(law):
    """Orient the always-recorded sign as positive.

    When H1 is negative, swapping command indices and reversing the test flag
    preserves the entire decision problem, including zero ties.
    """
    counts = Counter()
    for h in product(s.SIGNS, repeat=5):
        m = s.source(h, Q(1, 4), law) if law != "symmetric" else Q(sum(h), 8)
        t = 8 * h[0] * m
        assert t.denominator == 1
        counts[int(t)] += 1
    return counts


def multinomial(n, pa, pb):
    """Yield (matching count, opposite count, mass numerator), denominator 256**n."""
    pc = 256 - pa - pb
    for a in range(n + 1):
        weight = comb(n, a) * pa**a * pc ** (n - a)
        yield a, 0, weight
        for b in range(1, n - a + 1):
            weight = weight * (n - a - b + 1) * pb // (b * pc)
            yield a, b, weight


@cache
def response(a, b):
    """For smoothed counts (a+1,b+1), return hit numerator affine in true t.

    The only paid plans that can beat stopping answer either the noisy sign
    or its negative. Other paid plans ignore the signal and waste its cost.
    """
    d = a + b + 2
    base, slope, buys = HIT_DEN // 2, 0, 0
    for u, v in OBS:
        x, y = (b + 1) * u, (a + 1) * v
        # Best unpriced signed margins are |x+y|/(4d) and 3|y-x|/(16d).
        # To pay, their difference must strictly exceed twice the audit cost.
        if 6 * abs(y - x) - 8 * abs(x + y) > d:
            sign = s.sign(y - x)
            base += sign * 24 * (v - u)
            slope += sign * 3 * (v + u)
            buys += 1
        else:
            sign = s.sign(x + y)
            base += sign * 32 * (u + v)
            slope += sign * 4 * (v - u)
    return base, slope, buys


class Total:
    def __init__(self, t):
        self.t = t
        self.errors = defaultdict(int)
        self.mass = self.hits = self.buys = 0

    def add(self, a, b, weight):
        d = 8 * (a + b + 2)
        self.errors[d] += weight * (8 * (a - b) - self.t * (a + b + 2)) ** 2
        base, slope, paid = response(a, b)
        self.hits += weight * (base + slope * self.t)
        self.buys += weight * paid
        self.mass += weight

    def metrics(self, total):
        assert self.mass == total
        return {
            "prior_mse": fsum(
                value / (d * d * total) for d, value in self.errors.items()
            ),
            "success": self.hits / (total * HIT_DEN),
            "buy": self.buys / (total * len(OBS)),
            "net": (self.hits - 8 * self.buys) / (total * HIT_DEN),
        }


@cache
def conditional(n, t):
    # Only marginal count laws are needed for expected metrics. Rechecking a
    # logged event never duplicates it in either union estimator.
    parts = {policy: Total(t) for policy in POLICIES}
    for a, b, weight in multinomial(n, 16 * (8 + t), 8 - t):
        parts["visible"].add(a, b, weight)
        parts["ipw"].add(a, 16 * b, weight)
    for a, b, weight in multinomial(n, 8 + t, 8 - t):
        parts["random"].add(a, b, weight)
    for a in range(n + 1):
        weight = comb(n, a) * (8 + t) ** a * (8 - t) ** (n - a)
        parts["restored"].add(a, n - a, weight)
    return {
        p: counts.metrics((16 if p == "restored" else 256) ** n)
        for p, counts in parts.items()
    }


def study():
    rows = []
    for n, law in product((4, 16, 64, 256), LAWS):
        counts = histories(law)
        assert sum(counts.values()) == 32
        no_new = sum(c * (256 - 8 + t) ** n for t, c in counts.items()) / (32 * 256**n)
        for policy in POLICIES:
            values = {
                k: fsum(c * conditional(n, t)[policy][k] for t, c in counts.items())
                / 32
                for k in ("prior_mse", "success", "buy", "net")
            }
            rows.append(
                {
                    "n": n,
                    "law": law,
                    "policy": policy,
                    "no_random": 15**n / 16**n,
                    "no_new": no_new,
                    **values,
                }
            )
    return {
        "rows": rows,
        "n_unit": "training events per history",
        "no_random": "probability of zero random rechecks in one history",
        "no_new": "probability of zero previously unlogged signs revealed in one history",
        "prior_mse": "mean squared error of E[S|H]",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))

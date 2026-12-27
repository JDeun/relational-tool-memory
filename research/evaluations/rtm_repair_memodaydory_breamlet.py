"""BREAMLET. Two identical, independently inverted devices and a finite budget.

Fixed length. Condition on the policy's random seed. Every string of replies
determines its own commands. Write S for the sum of replies, T for the sum
after negating replies on device 1. At length k put
 f(s)=(1-e)^((k+s)/2) e^((k-s)/2), h(s)=(f(s)+f(-s))/2.
For L=+, the transcript likelihood is
 (1-q)^2 f(S)+q^2 f(-S)+q(1-q)(f(T)+f(-T)).
For L=- the S terms interchange. Thus the difference is
 (1-2q)(f(S)-f(-S)), independent of the commands. The unconditional mass
is M=A h(S)+B h(T), A=(1-q)^2+q^2, B=2q(1-q). With uniform L, the fixed
length MAP hit rate is 1/2 plus |1-2q|/4 times the sum over j=0..k of
 binom(k,j) |f(2j-k)-f(k-2j)|.
All policies therefore agree at fixed length. This does not imply that
arbitrary stopping policies agree: their costs and surviving histories vary.

Optimal stopping. Let W_k(s,t) be the *unnormalized* excess net reward over
stopping, at s=|S|, t=|T|, including the probability mass of that prefix.
At the horizon W=0. The one-check gain before cost is g(s)=0 except at
s=0, where it is h(0)|1-2q||1-2e|/2. This follows by summing the absolute
likelihood differences for S+1,S-1: away from zero they have the same sign
or one is zero. Let d(x)=|x-1|, u(x)=x+1. The two possible child sums are
 W(d(s),d(t))+W(u(s),u(t)) and W(d(s),u(t))+W(u(s),d(t)),
using W at k+1. W_k is the positive part of g(s)-price*M plus the larger
child sum. No further probability factor is needed on unnormalized W.

On each parity lattice 0,2,... or 1,3,..., d and u are nondecreasing and
d<=u. Inductively W is nonincreasing in both arguments and supermodular
(the sum at the low-low and high-high corners dominates the off-diagonal
sum). Hence the first child sum is always optimal. It is itself decreasing
and supermodular by coordinatewise monotone substitution. The additive
term is separable and decreasing since h is nondecreasing on nonnegative
arguments. Positive part preserves this property: if corners a,b,c,d
are ordered a>=b,c>=d with a+d>=b+c, then a_++d_+>=b_++c_+ (immediate
if b or c is nonpositive; otherwise by dropping a negative d). The induction
starts at zero. From S=T=0, repeatedly choosing device 0 keeps S=T and
realizes the optimal aligned child sum at every continuation. Thus one
device attains the optimal stopping value for ANY finite horizon and
nonnegative common price in this model. Ties prefer stop then device 0.
The proof uses identical independent device priors, iid per-read noise,
and symmetric classification with uniform sign. It does not cover a third
device, asymmetric priors, or a different objective.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
from typing import NamedTuple

RATES = (Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8))
ERRORS = (Q(1, 16), Q(1, 8), Q(1, 4))
PRICES = (Q(), Q(1, 512), Q(1, 128), Q(1, 32), Q(1, 8))
HORIZONS = range(1, 13)
STOP = -1


@cache
def likelihood(e, k, s):
    if abs(s) > k or (k + s) % 2:
        raise ValueError("unreachable sum")
    good = (k + s) // 2
    return (e.denominator - e.numerator) ** good * e.numerator ** (k - good)


@cache
def mass(q, e, k, s, t):
    """Joint L=+, L=- integer masses. None denotes the independent one-device DP."""
    a, d = q.numerator, q.denominator
    b = d - a
    x, y = likelihood(e, k, s), likelihood(e, k, -s)
    if t is None:
        return d * (b * x + a * y), d * (a * x + b * y)
    mixed = a * b * (likelihood(e, k, t) + likelihood(e, k, -t))
    pos, neg = b * b * x + a * a * y + mixed, b * b * y + a * a * x + mixed
    if pos - neg != d * (b - a) * (x - y):
        raise ArithmeticError("policy-dependent sign difference")
    return pos, neg


def denominator(q, e, k):
    return 2 * q.denominator**2 * e.denominator**k


def fixed(q, e, k):
    raw = diff = total = 0
    for count in range(k + 1):
        s = 2 * count - k
        a, b = mass(q, e, k, s, None)
        copies = comb(k, count)
        raw += copies * max(a, b)
        total += copies * (a + b)
        diff += copies * abs(likelihood(e, k, s) - likelihood(e, k, -s))
    result = Q(raw, total)
    formula = Q(1, 2) + abs(1 - 2 * q) * Q(diff, 4 * e.denominator**k)
    if total != denominator(q, e, k) or result != formula:
        raise ArithmeticError("fixed length formula")
    return result


class Node(NamedTuple):
    hits: int
    calls: int
    action: int

    def value(self, price):
        return self.hits * price.denominator - self.calls * price.numerator


def audit_lattice(excess, k):
    """Check symmetry, monotonicity, and all adjacent increasing differences."""
    for (s, t), value in excess.items():
        if value < 0 or value != excess[abs(s), abs(t)]:
            raise ArithmeticError("invalid symmetry or negative stopping excess")
    for s, t in product(range(k % 2, k + 1, 2), repeat=2):
        v = excess[s, t]
        if (s < k and v < excess[s + 2, t]) or (t < k and v < excess[s, t + 2]):
            raise ArithmeticError("nonmonotone excess")
        if (
            s < k
            and t < k
            and v + excess[s + 2, t + 2] < excess[s + 2, t] + excess[s, t + 2]
        ):
            raise ArithmeticError("non-supermodular excess")


def optimize(q, e, price, horizon, devices):
    """Enumerate signed states and both actions without assuming the theorem."""
    if devices not in (1, 2) or not 0 <= q <= 1 or not 0 <= e <= 1 or price < 0:
        raise ValueError("invalid decision problem")
    later = {}
    examined = 0
    for k in range(horizon, -1, -1):
        sums = range(-k, k + 1, 2)
        scale = e.denominator ** (horizon - k)
        current = {}
        excess = {}
        for s, t in product(sums, (None,) if devices == 1 else sums):
            pos, neg = mass(q, e, k, s, t)
            # A tied terminal decision returns +1.
            stop = Node(scale * (max(pos, neg)), 0, STOP)
            best = stop
            if k < horizon:
                for i in range(devices):
                    direction = 1 if i == 0 else -1
                    low = later[s - 1, None if devices == 1 else t - direction]
                    high = later[s + 1, None if devices == 1 else t + direction]
                    choice = Node(
                        low.hits + high.hits,
                        low.calls + high.calls + scale * (pos + neg),
                        i,
                    )
                    if choice.value(price) > best.value(price):
                        best = choice
            current[s, t] = best
            excess[s, t] = best.value(price) - stop.value(price)
            examined += 1
        if devices == 2:
            audit_lattice(excess, k)
        later = current
    result = later[0, None if devices == 1 else 0]
    den = denominator(q, e, horizon)
    hits = Q(result.hits, den)
    calls = Q(result.calls, den)
    return {
        "hit": hits,
        "checks": calls,
        "net": hits - price * calls,
        "first": result.action,
        "states_checked": examined,
    }


def audit():
    cases = []
    for q, e, fee, k in product(RATES, ERRORS, PRICES, HORIZONS):
        one, two = (optimize(q, e, fee, k, d) for d in (1, 2))
        fixed_hit = fixed(q, e, k)
        if one["net"] != two["net"] or (fee == 0 and one["net"] != fixed_hit):
            raise ArithmeticError("finite comparison disagrees with derivation")
        cases.append(
            {
                "q": q,
                "e": e,
                "price": fee,
                "horizon": k,
                "fixed_hit": fixed_hit,
                "one": one,
                "two": two,
                "gain": two["net"] - one["net"],
            }
        )
    return {
        "cases": cases,
        "settings": len(cases),
        "positive_gains": sum(row["gain"] > 0 for row in cases),
        "max_gain": max(row["gain"] for row in cases),
        "different_expected_checks": sum(
            row["one"]["checks"] != row["two"]["checks"] for row in cases
        ),
        "proof": __doc__,
        "note": "first=-1 stops. Signed DP uses exact integer masses. The numerical grid is a check, not the basis of the general proof.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )

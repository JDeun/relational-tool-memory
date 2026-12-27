"""HAKE. Finite-horizon probe decisions from truncated mixed moments."""

import json
from fractions import Fraction as Q
from math import comb, factorial
from typing import NamedTuple

K = Q(1, 2)
SIGNS = (-1, 1)


class Values(NamedTuple):
    skip: Q
    pay: Q

    @property
    def action(self):
        return "pay" if self.pay > self.skip else "skip"


def independent(rates, weights):
    if len(rates) != len(weights) or sum(weights) != 1 or min(weights) < 0:
        raise ValueError("invalid population weights")
    return tuple((x, w / 2, w / 2) for x, w in zip(rates, weights, strict=True) if w)


def explicit(belief, steps, fee):
    """Unnormalized dynamic program over each rate and both signs."""

    def branch(z):
        neg = pos = Q()
        after = []
        for x, left, right in belief:
            if z is not None:
                left *= (1 - z * K) / 2
                right *= (1 + z * K) / 2
            neg += left
            pos += right
            if steps > 1:
                stay = (1 + x) / 2
                flip = 1 - stay
                after.append(
                    (x, stay * left + flip * right, flip * left + stay * right)
                )
        reward = max(neg, pos)
        if z is not None:
            reward -= fee * (neg + pos)
        if steps > 1:
            reward += max(explicit(after, steps - 1, fee))
        return reward

    return Values(branch(None), sum(branch(z) for z in SIGNS))


def moments(belief, h):
    c = tuple(sum((l + r) * x**j for x, l, r in belief) for j in range(h))
    s = tuple(sum((r - l) * x**j for x, l, r in belief) for j in range(h))
    return c, s


def truncated(c, s, fee):
    """Normalized recursion. The vectors lose their highest order every tick."""
    if not c or len(c) != len(s) or c[0] != 1:
        raise ValueError("invalid moment lengths or mass")
    skip = (1 + abs(s[0])) / 2
    pay = (1 + max(abs(s[0]), K)) / 2 - fee
    if len(c) > 1:
        skip += max(truncated(c[:-1], s[1:], fee))
        for z in SIGNS:
            d = 1 + z * K * s[0]
            new_c = tuple(
                (a + z * K * b) / d for a, b in zip(c[:-1], s[:-1], strict=True)
            )
            new_s = tuple(
                (b + z * K * a) / d for a, b in zip(c[1:], s[1:], strict=True)
            )
            pay += d * max(truncated(new_c, new_s, fee)) / 2
    return Values(skip, pay)


def parity(h):
    if h < 2:
        raise ValueError("at least two ticks")
    n = h - 1
    width = Q(1, 2 ** (h + 3))
    start = Q(1, 2) - width
    spacing = width / n
    rates = [start + i * spacing for i in range(h)]
    return tuple(
        independent(
            rates,
            [Q(comb(n, i), 2 ** (n - 1)) if i % 2 == side else Q() for i in range(h)],
        )
        for side in (0, 1)
    )


def later_cap(rate, h):
    # For any past information and no further probes, paying now improves
    # accuracy at lag j by max(0, K*C_j - |S_j|)/2. Bound each C_j by rate^j.
    return K * sum((rate**i for i in range(h - 1)), Q()) / 2


def compare(pair, h, fee=None):
    vectors = [moments(b, h) for b in pair]
    (c, s), (other, t) = vectors
    if c[:-1] != other[:-1] or c[-1] == other[-1] or any(s + t):
        raise ArithmeticError("expected only the final decay moment to differ")
    gains = [K * sum(x) / 2 for x, _ in vectors]
    maximum = max(x for b in pair for x, _, _ in b)
    bound = later_cap(maximum, h)
    general = fee is None
    if general:
        n = h - 1
        spacing = Q(1, n * 2 ** (h + 3))
        delta = Q((-1) ** n * factorial(n), 2 ** (n - 1)) * spacing**n
        if c[-1] - other[-1] != delta:
            raise ArithmeticError("finite difference mismatch")
        fee = sum(gains) / 2
        # Derivative of sum x^j is bounded by 4 on [0,1/2].
        lower = K * (Q(1, 2**n) - 4 * spacing * n) / 2
        if min(gains) - bound < lower or lower <= 0:
            raise ArithmeticError("later-payment margin lost")
    if not bound < fee or not min(gains) < fee < max(gains):
        raise ArithmeticError("midpoint cannot separate these actions")
    rows = []
    for belief, (x, y), gain in zip(pair, vectors, gains, strict=True):
        # Strict bound on any later payment, applied by backwards induction.
        values = Values(Q(h, 2), Q(h, 2) + gain - fee)
        if h <= 6:
            direct = explicit(belief, h, fee)
            reduced = truncated(x, y, fee)
            if direct != reduced or direct != values:
                raise ArithmeticError("dynamic programs disagree")
        rows.append(
            {
                "last_moment": str(x[-1]),
                "gain": str(gain),
                "skip": str(values.skip),
                "pay": str(values.pay),
                "net": str(values.pay - values.skip),
                "action": values.action,
            }
        )
    return {
        "h": h,
        "dp_checked": h <= 6,
        "fee": str(fee),
        "later_cap": str(bound),
        "margin": str(fee - bound),
        "moment_difference": str(c[-1] - other[-1]),
        "rows": rows,
    }


def audit():
    rates = (Q(1, 4), Q(1, 2), Q(3, 4))
    pair = tuple(independent(rates, [w, 1 - 2 * w, w]) for w in (Q(1, 8), Q(3, 8)))
    return {
        "kappa": str(K),
        "three": compare(pair, 3, Q(57, 128)),
        "parity": [compare(parity(h), h) for h in range(2, 13)],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))

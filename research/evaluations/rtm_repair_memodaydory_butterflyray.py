"""BUTTERFLYRAY. One query, one instrument, two hidden random polarities.

Given observed projections X_i=a S_i D_i + Z_i where S_i,D_i are independent
fair signs, each unprobed S_i is still fair. A choice using the observations
and the cue cannot change this. Given instrument j's reply Y=D_j E, with
bias b_j=E[E], the selected sign has posterior mean b_j Y tanh(a X_j).
The sign to be queried later is uniform, so the conditional mean of the
answer before the question is half that. The optimal common bit is
sign(Y X_j); the expected hit is 1/2 + b_j |tanh(a X_j)| / 4. Consequently
maximizing b_j |tanh(a X_j)| before the reply is already optimal. Randomized
actions cannot improve a maximum of conditional expectations.

Write A and B for independent absolute posterior magnitudes of masked signs.
With b >= c, the weaker instrument wins iff A < c B / b. Its probability
is E[F(c B/b)]. For the value, P(max(b A,c B)>s)=1-F(s/b) F(s/c).
Both integrands are monotone in the displayed integration variable. The
reported bounds account for discretization only, not machine rounding.
"""

import json
from math import atanh, erfc, fsum, sqrt
from typing import NamedTuple

N = 65536
SQRT2 = sqrt(2.0)
B = 7 / 8
C = 1 / 2


class Bounds(NamedTuple):
    low: float
    high: float

    def hit(self, factor=1.0):
        return Bounds(0.5 + factor * self.low / 4, 0.5 + factor * self.high / 4)


def cdf(x, a):
    if a <= 0:
        raise ValueError("amplitude")
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    z = atanh(x) / a
    return 0.5 * (erfc((a - z) / SQRT2) - erfc((a + z) / SQRT2))


def maximum(a, b, c, n):
    if not b >= c > 0 or n < 1:
        raise ValueError("weights or grid")
    low = b * fsum(1 - cdf(i / n, a) * cdf(i * b / (n * c), a) for i in range(1, n)) / n
    return Bounds(low, low + b / n)


def weaker(a, b, c, n):
    if not b >= c > 0 or n < 1:
        raise ValueError("weights or grid")
    f = g = 0.0
    low = []
    high = []
    for i in range(1, n + 1):
        cur = cdf(i / n, a)
        cut = cdf(c * i / (b * n), a)
        p = cur - f
        if p < -1e-14 or cut < g - 1e-14:
            raise ArithmeticError("nonmonotone CDF")
        low.append(p * g)
        high.append(p * cut)
        f, g = cur, cut
    return Bounds(fsum(low), fsum(high))


def scenario(a):
    both = maximum(a, B, C, N).hit()
    strength = maximum(a, 1, 1, N).hit((B + C) / 2)
    # E|tanh(a X)| = 1-2 P(sign X wrong).
    cue = 0.5 + B * (1 - erfc(a / SQRT2)) / 4
    off = weaker(a, B, C, N)
    return {
        "a": a,
        "both": both._asdict(),
        "strength": strength._asdict(),
        "cue": cue,
        "choose_weaker": off._asdict(),
        "strict": both.low > max(cue, strength.high),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "bins": N,
                "proof": __doc__,
                "scenarios": [scenario(a) for a in (0.75, 1.25, 2.0)],
            },
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )

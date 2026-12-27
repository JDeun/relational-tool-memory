"""SKYLARK. Integrate a probe decision over one future command reading.

Each response has affine joint masses in the missing probability x.
Store their difference D = P(Y=1,response) - P(Y=0,response) at x=0,1.
For a signed decision f, hit probability is (1 + sum E[f D])/2. The
independent optimum uses the sign of each line, hence at most one cut.
Under dependence, evaluate the *same* decisions at all four corners.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

PASSIVE = (0.375, 0.625)
COST = 1 / 64
TOL = 1e-12


def probability(x):
    p = float(x)
    if not 0 <= p <= 1:
        raise ValueError("expected a probability")
    return p


@dataclass(frozen=True, eq=False, slots=True)
class Bank:
    """Identity hashing keeps cache lookups independent of the support size."""

    xs: tuple
    mass: tuple
    moment: tuple

    @property
    def mean(self):
        return self.moment[-1]

    def decision(self, left, right, threshold=0.0):
        """Return E[f(x)(1-x)], E[f(x)x] for f=+1 above threshold, else -1."""
        low = left > threshold
        if low == (right > threshold):
            return (1 - self.mean, self.mean) if low else (self.mean - 1, -self.mean)
        crossing = (threshold - left) / (right - left)
        # Strict positives exclude a tie, whether the line rises or falls.
        if low:
            k = bisect_left(self.xs, crossing)
            mass = 2 * self.mass[k] - 1
            moment = 2 * self.moment[k] - self.mean
        else:
            k = bisect_right(self.xs, crossing)
            mass = 1 - 2 * self.mass[k]
            moment = self.mean - 2 * self.moment[k]
        return mass - moment, moment


def bank(xs):
    counts = Counter(map(probability, xs))
    n = sum(counts.values())
    if not n:
        raise ValueError("empty calibration distribution")
    support = tuple(sorted(counts))
    mass, moment = [0], [0.0]
    for x in support:
        mass.append(mass[-1] + counts[x])
        moment.append(moment[-1] + x * counts[x])
    return Bank(support, tuple(m / n for m in mass), tuple(m / n for m in moment))


def source_lines(weighted, channel):
    a, b = weighted
    positive = a * channel[0] + b * channel[1]
    return a + b - positive, positive


def endpoints(first, known, end, q, channel, x):
    """Return signed response masses in skip, S0, S1, A0, A1, B0, B1 order."""
    a, b = (x, known) if first else (known, x)
    u, v = 2 * end[0] - 1, 2 * end[1] - 1
    # Weighted per-source effect on the final bit.
    r = (1 - q) * ((1 - a) * u + a * v)
    s = q * ((1 - b) * u + b * v)
    total = r + s
    # If a probe checks the unselected command, its response is independent
    # of the final bit conditional on that source.
    probe_a = ((1 - q) * ((1 - a) * u + 7 * a * v) + s * (1 + 6 * a)) / 8
    probe_b = (q * ((1 - b) * u + 7 * b * v) + r * (1 + 6 * b)) / 8
    return (r, s), (
        total,
        *source_lines((r, s), channel),
        total - probe_a,
        probe_a,
        total - probe_b,
        probe_b,
    )


def bounds(passive, source):
    """Extremes of P(S=1|R,Z=z), given P(Z=z|R) and P(S=1|R)."""
    return max(0.0, passive + source - 1) / passive, min(passive, source) / passive


def evaluate(decision, left, right):
    return decision[0] * left + decision[1] * right


@lru_cache(maxsize=4096)
def _values(first, known, end, prior, z, channel, dist, robust):
    p0, p1 = PASSIVE if z else PASSIVE[::-1]
    q = prior * p1 / ((1 - prior) * p0 + prior * p1)
    w0, left = endpoints(first, known, end, q, channel, 0)
    w1, right = endpoints(first, known, end, q, channel, 1)
    hits = [
        evaluate(dist.decision(a, b), a, b) for a, b in zip(left, right, strict=True)
    ]
    source = hits[1] + hits[2]
    if robust:
        # Match the final reader's threshold P(Y=1|response) > 1/2 + TOL.
        # Source response probabilities are constant in x. Freeze decisions
        # *before* varying the conditional joint laws, even at ties.
        pos = (1 - q) * channel[0] + q * channel[1]
        zero = dist.decision(left[1], right[1], 2 * TOL * (1 - pos))
        one = dist.decision(left[2], right[2], 2 * TOL * pos)
        worst = []
        for corner in product(bounds(p0, channel[0]), bounds(p1, channel[1])):
            a, b = source_lines(w0, corner)
            c, d = source_lines(w1, corner)
            worst.append(evaluate(zero, a, c) + evaluate(one, b, d))
        source = min(worst)
    return (
        (1 + hits[0]) / 2,
        (1 + source) / 2 - COST,
        (1 + hits[3] + hits[4]) / 2 - COST,
        (1 + hits[5] + hits[6]) / 2 - COST,
    )


def choose(first, known, end, prior, z, channel, dist, robust=False):
    """Choose among skip, source, A, B after the passive observation z."""
    if first not in (0, 1) or z not in (0, 1) or not isinstance(dist, Bank):
        raise ValueError("expected a command role, binary passive signal and bank")
    u, v = map(probability, end)
    lo, hi = map(probability, channel)
    values = _values(
        first, probability(known), (u, v), probability(prior), z, (lo, hi), dist, robust
    )
    if robust:
        best = max(values[0], values[2], values[3])
        if values[1] > best + TOL:
            return 1
        return next(i for i in (0, 2, 3) if best - values[i] <= TOL)
    best = max(values)
    return next(i for i, v in enumerate(values) if best - v <= TOL)

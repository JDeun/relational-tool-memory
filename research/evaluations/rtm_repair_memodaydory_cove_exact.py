"""Independent exact and covariance checks for one optional COVE observation.

Actions 0 through 3 measure E0, E1, W, C, respectively. Action 4 skips.
Each row contains Pr(Z=1), Pr(Y=1|Z=0), Pr(Y=1|Z=1), expected accuracy
and Brier loss. The skip row repeats the prior in both forecast positions.
"""

from fractions import Fraction as F
from itertools import product
from math import lcm

_HALF = F(1, 2)


def _probabilities(values, size):
    if type(values) not in (tuple, list) or len(values) != size:
        raise ValueError(f"Expected {size} probabilities")
    if any(type(p) not in (F, int) or not 0 <= p <= 1 for p in values):
        raise ValueError("Expected exact probabilities in [0, 1]")
    return tuple(map(F, values))


def _weights(p, denom):
    ones = p.numerator * (denom // p.denominator)
    return denom - ones, ones


def exact(means, roles):
    """Enumerate the joint masses of each observation and the binary target.

    means gives the independent probabilities of E0, E1, W and C. roles
    gives the two conditional probabilities of R=1 for C=0 and C=1.
    """
    means = _probabilities(means, 4)
    roles = _probabilities(roles, 2)
    weights = [_weights(p, p.denominator) for p in means]
    # The two C branches must have the same role-weight denominator even
    # when, for example, only one branch has deterministic R.
    common = lcm(*(p.denominator for p in roles))
    conditional = [_weights(p, common) for p in roles]
    prior = [0, 0]
    # Index by action, noisy observation, then target. Integer masses
    # within one action share a denominator until the final reduction.
    tables = [[[0, 0], [0, 0]] for _ in range(4)]
    for e0, e1, w, c, r in product((0, 1), repeat=5):
        bits = (e0, e1, w, c)
        mass = conditional[c][r]
        for pair, bit in zip(weights, bits, strict=True):
            mass *= pair[bit]
        if not mass:
            continue
        y = (e0, e1)[r ^ w]
        prior[y] += mass
        # A single call is made, so errors need only be enumerated for
        # that call. The other actions are separate counterfactuals.
        for table, bit, odds in zip(tables, bits, (4, 4, 9, 9), strict=True):
            for noise, weight in ((0, odds), (1, 1)):
                table[bit ^ noise][y] += mass * weight

    rows = []
    for table in tables:
        total = sum(map(sum, table))
        hits = 0
        loss = F(0)
        forecasts = []
        for zeros, ones in table:
            # Both observations have positive mass even at degenerate means.
            p = F(ones, zeros + ones)
            forecasts.append(p)
            hits += ones if p > _HALF else zeros
            loss += zeros * p**2 + ones * (1 - p) ** 2
        rows.append((F(sum(table[1]), total), *forecasts, F(hits, total), loss / total))
    p = F(prior[1], sum(prior))
    loss = (prior[0] * p**2 + prior[1] * (1 - p) ** 2) / sum(prior)
    rows.append((F(0), p, p, F(max(prior), sum(prior)), loss))
    return rows


def pick(rows):
    """Maximize accuracy, preferring no call on a tie, then loss and index."""
    if len(rows) != 5:
        raise ValueError("Expected four actions and a skip row")
    return min(range(5), key=lambda i: (-rows[i][3], i != 4, rows[i][4], i))


def _covariance(means, roles):
    """Derive the same rows from four first-order covariances, without enumeration."""
    m0, m1, w, c = means
    r0, r1 = roles
    r = (1 - c) * r0 + c * r1
    lane = w + (1 - 2 * w) * r
    prior = (1 - lane) * m0 + lane * m1
    variance = prior * (1 - prior)
    # Each slope is the change in the target mean when the corresponding
    # input bit moves from 0 to 1. Multiplying by its variance gives Cov(Y,X).
    slopes = (
        1 - lane,
        lane,
        (1 - 2 * r) * (m1 - m0),
        (1 - 2 * w) * (r1 - r0) * (m1 - m0),
    )
    rows = []
    for i, (x, slope) in enumerate(zip(means, slopes, strict=True)):
        error = F(1, 5) if i < 2 else F(1, 10)
        z = error + (1 - 2 * error) * x
        cov = (1 - 2 * error) * x * (1 - x) * slope
        post0 = prior - cov / (1 - z)
        post1 = prior + cov / z
        # Accuracy is 1/2 plus expected absolute distance from the tie.
        margin = prior - _HALF
        accuracy = _HALF + abs((1 - z) * margin - cov) + abs(z * margin + cov)
        brier = variance - cov**2 / (z * (1 - z))
        rows.append((z, post0, post1, accuracy, brier))
    rows.append((F(0), prior, prior, _HALF + abs(prior - _HALF), variance))
    return rows


def _best(rows):
    # Independent scan. A measurement must strictly improve on skipping.
    chosen = 4
    for i in range(4):
        if rows[i][3] > rows[chosen][3] or (
            chosen != 4
            and rows[i][3] == rows[chosen][3]
            and rows[i][4] < rows[chosen][4]
        ):
            chosen = i
    return chosen


def verify():
    """Require exact agreement in all five columns, the prior, and the action."""
    count = 0
    for values in ((F(0), _HALF, F(1)), (F(1, 4), F(3, 4))):
        for case in product(values, repeat=6):
            tabulated = exact(case[:4], case[4:])
            predicted = _covariance(case[:4], case[4:])
            if tabulated != predicted:
                raise ArithmeticError(f"Posterior or risk mismatch at {case}")
            if pick(tabulated) != _best(predicted):
                raise ArithmeticError(f"Action mismatch at {case}")
            count += 1
    return count


if __name__ == "__main__":
    print(verify())

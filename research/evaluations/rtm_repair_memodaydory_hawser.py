"""HAWSER. Exact one-step decisions after independent calibration records.

One hidden environment persists across calibration and deployment. Conditional
on it, each case redraws S, D and the independent measurement noise. The
future cases used to amortize calibration do not update the frozen policy.
"""

import json
from fractions import Fraction as F
from math import comb, lcm

NOISE = F(3, 16)
COST = F(1, 50)
SIZES = (0, 4, 16, 64)
KEEP = (False, True, True)
INVERT = (False, False, False)
FOLLOW = (True, True, False)
ACTIONS = (KEEP, INVERT) + tuple(
    (True, k0, k1) for k0 in (True, False) for k1 in (True, False)
)


def law(p, d, both=None):
    """Joint probabilities in A0Z0, A0Z1, A1Z0, A1Z1 order."""
    p, d = F(p), F(d)
    both = p * d if both is None else F(both)
    sd = (1 - p - d + both, d - both, p - both, both)
    if min(sd) < 0:
        raise ValueError("Infeasible joint probability")
    result = [F(0)] * 4
    for i, mass in enumerate(sd):
        s, change = divmod(i, 2)
        for noise, prob in enumerate((1 - NOISE, NOISE)):
            a, z = s ^ change, change ^ noise
            result[2 * a + z] += mass * prob
    return tuple(result)


def _hits(table, action):
    _, k0, k1 = action
    return table[2 * int(k0)] + table[1 + 2 * int(k1)]


def _net(table, action):
    """Scaled utility. Integer input masses stay integral in the history loop."""
    return COST.denominator * _hits(table, action) - COST.numerator * action[0] * sum(
        table
    )


def _record(hits, calls, total):
    accuracy, rate = F(hits, total), F(calls, total)
    return {"accuracy": accuracy, "calls": rate, "utility": accuracy - COST * rate}


def score(table, action):
    """Score (ask, keep when Z=0, keep when Z=1) under a joint law."""
    if action not in ACTIONS or len(table) != 4 or min(table) < 0 or sum(table) <= 0:
        raise ValueError("Invalid action or joint law")
    total = sum(table)
    return _record(_hits(table, action), total if action[0] else 0, total)


def _direction(table):
    a, b, c, d = table
    return KEEP if c + d >= a + b else INVERT


def choose(table):
    """Compare optimized conditional decisions with the best unobserved action."""
    a, b, c, d = table
    plain = _direction(table)
    ask = (True, c >= a, d >= b)
    return ask if _net(table, ask) > _net(table, plain) else plain


def _verify(table):
    # max returns the first tie. ACTIONS is ordered skip first, then keep.
    decision = choose(table)
    exhaustive = max(ACTIONS, key=lambda action: _net(table, action))
    if decision != exhaustive:
        raise ArithmeticError("Six-action policy mismatch")
    return decision


def _counts(n, left, right, paired):
    """Return equally scaled likelihood masses under the two environments.

    Each ordered sample with the same count vector has the same likelihood.
    Include its multinomial multiplicity once, using only integer operations.
    """
    if not paired:
        for k in range(n + 1):
            size = comb(n, k)
            yield tuple(
                size * sum(t[:2]) ** (n - k) * sum(t[2:]) ** k for t in (left, right)
            )
        return
    powers = [[[cell**i for i in range(n + 1)] for cell in t] for t in (left, right)]
    for a in range(n + 1):
        ca = comb(n, a)
        for b in range(n - a + 1):
            cab = ca * comb(n - a, b)
            rest = n - a - b
            for c in range(rest + 1):
                d = rest - c
                size = cab * comb(rest, c)
                yield tuple(
                    size * p[0][a] * p[1][b] * p[2][c] * p[3][d] for p in powers
                )


def _threshold(d, t, left, right):
    # The lower and higher semantic hit probabilities are 1-t and t.
    q = ((1 - t) * left + t * right) / (left + right)
    keep = q >= F(1, 2)
    gain = max(0, d - NOISE) * abs(2 * q - 1)
    if gain > COST:
        return True, keep, not keep
    return KEEP if keep else INVERT


def _evaluate(n, d, laws, paired=False, t=None):
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative calibration size")
    scale = lcm(*(x.denominator for table in laws for x in table))
    left, right = (tuple(int(x * scale) for x in table) for table in laws)
    if sum(left) != scale or sum(right) != scale:
        raise ArithmeticError("Invalid integer scaling")
    weak = FOLLOW if d == F(1, 4) else KEEP
    totals = {name: [0, 0] for name in ("weak", "direction", "always", "optimal")}
    mass_left = mass_right = 0
    for a, b in _counts(n, left, right, paired):
        if not a + b:
            continue
        mass_left += a
        mass_right += b
        # Equal prior. These are joint masses of history and the next event.
        table = tuple(a * x + b * y for x, y in zip(left, right, strict=True))
        optimal = _verify(table)
        if t is not None and optimal != _threshold(d, t, a, b):
            raise ArithmeticError("Independent threshold disagrees with enumeration")
        for name, action in (
            ("weak", weak),
            ("direction", _direction(table)),
            ("always", FOLLOW),
            ("optimal", optimal),
        ):
            totals[name][0] += _hits(table, action)
            totals[name][1] += sum(table) if action[0] else 0
    if mass_left != scale**n or mass_right != scale**n:
        raise ArithmeticError("Calibration mass lost")
    total = (mass_left + mass_right) * scale
    result = {
        name: _record(hits, calls, total) for name, (hits, calls) in totals.items()
    }
    oracle = [_verify(table) for table in (left, right)]
    result["oracle"] = _record(
        _hits(left, oracle[0]) + _hits(right, oracle[1]),
        scale * sum(action[0] for action in oracle),
        2 * scale,
    )
    if (
        not result["oracle"]["utility"]
        >= result["optimal"]["utility"]
        >= max(result[name]["utility"] for name in ("weak", "direction", "always"))
    ):
        raise ArithmeticError("Unexpected policy ranking")
    return result


def independent(n, d, t):
    """Independent semantic and convention events. History reveals A alone."""
    d, t = F(d), F(t)
    if d not in (F(1, 8), F(1, 4)) or not F(1, 2) <= t <= 1:
        raise ValueError("Unexpected change rate or semantic prior")
    return _evaluate(n, d, (law(1 - t, d), law(t, d)), t=t)


def dependent(n, paired=False):
    """The same A marginal hides opposite associations with the check signal."""
    d = F(1, 4)
    laws = (law(F(7, 10), d, F(9, 40)), law(F(3, 10), d, F(1, 40)))
    if any(sum(x[2:]) != F(1, 2) for x in laws):
        raise ArithmeticError("A alone distinguishes the two environments")
    return _evaluate(n, d, laws, paired=paired)


def horizon(n, gain):
    """Smallest integer k with k * per-case gain strictly above n check costs."""
    return None if gain <= 0 else (COST * n) // F(gain) + 1


def report():
    independent_rows = []
    dependent_rows = []
    for n in SIZES:
        for d in (F(1, 8), F(1, 4)):
            for t in (F(7, 10), F(11, 20)):
                independent_rows.append(
                    {"n": n, "d": d, "t": t, "policies": independent(n, d, t)}
                )
        plain = dependent(n)
        pairs = dependent(n, paired=True)
        gain = pairs["optimal"]["utility"] - plain["optimal"]["utility"]
        dependent_rows.append(
            {
                "n": n,
                "onlyA": plain,
                "paired": pairs,
                "calibrationCost": n * COST,
                "gain": gain,
                "minFutureCases": horizon(n, gain),
            }
        )
    return {"independent": independent_rows, "dependent": dependent_rows}


if __name__ == "__main__":
    print(
        json.dumps(report(), sort_keys=True, indent=2, allow_nan=False, default=float)
    )

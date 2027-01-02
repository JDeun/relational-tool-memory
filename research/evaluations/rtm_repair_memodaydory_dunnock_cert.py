"""DUNNOCK. Certify a common inspection before reading one command.

Only the action is certified. Each answer following an inspection still
requires a separate check. For a response, let D be the joint positive
answer mass minus the joint negative answer mass. The utility of an action
is (1 + sum |D|) / 2 minus its fee. Each D is affine in the missing reading
x, so the difference of two utilities is affine between consecutive zeros
of those response lines. Check every such vertex, including 0 and 1.
"""

from fractions import Fraction
from functools import lru_cache

from rtm_repair_memodaydory_skylark_value import COST, endpoints

# The downstream binary64 action chooser treats a 1e-12 gap as a tie.
# Require a larger strict gap here. The geometry itself uses exact ratios.
GUARD = Fraction(1, 10**10)
FEE = Fraction(COST)


def vertices(left, right):
    """Exact cuts. A line vanishing identically requires no interior cut."""
    points = {Fraction(0), Fraction(1)}
    for a, b in zip(left, right, strict=True):
        if (a < 0 < b) or (b < 0 < a):
            points.add(a / (a - b))
    return sorted(points)


def utilities(lines):
    skip, s0, s1, a0, a1, b0, b1 = map(abs, lines)
    return (
        (1 + skip) / 2,
        (1 + s0 + s1) / 2 - FEE,
        (1 + a0 + a1) / 2 - FEE,
        (1 + b0 + b1) / 2 - FEE,
    )


@lru_cache(maxsize=8192)
def _certify(first, known, end, q, channel):
    # With both conditional answer probabilities on the same side of 1/2,
    # no observation can improve expected accuracy. All probes cost money.
    if max(end) <= 0.5 or min(end) >= 0.5:
        return 0
    params = (
        first,
        Fraction(known),
        tuple(map(Fraction, end)),
        Fraction(q),
        tuple(map(Fraction, channel)),
    )
    left = endpoints(*params, Fraction(0))[1]
    right = endpoints(*params, Fraction(1))[1]
    winner = None
    for point in vertices(left, right):
        lines = (a + (b - a) * point for a, b in zip(left, right, strict=True))
        values = utilities(lines)
        act = max(range(4), key=values.__getitem__)
        if winner is not None and act != winner:
            return None
        if any(values[act] - v <= GUARD for i, v in enumerate(values) if i != act):
            return None
        winner = act
    return winner


def certify(first, known, end, q, channel):
    """Return action 0..3 or None to request the missing command reading.

    first is the physical command index. q already conditions on the passive
    observation. No distributional assumption on the missing reading.
    """
    if first not in (0, 1):
        raise ValueError("expected a physical command index")
    u, v = map(float, end)
    lo, hi = map(float, channel)
    known, q = float(known), float(q)
    if not all(0 <= p <= 1 for p in (known, u, v, q, lo, hi)):
        return None
    return _certify(first, known, (u, v), q, (lo, hi))

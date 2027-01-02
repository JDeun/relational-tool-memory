"""TACK checks a fixed conservative VANE policy under asymmetric cue noise.

An independent calibration panel in each regime can only enable or disable
the fixed rule. Neither panel changes its parameters or supplies fresh cues.
Positive changes denote more correct predictions and fewer calls than reset.
"""

import json
from fractions import Fraction as F
from functools import lru_cache

if __package__:
    from . import rtm_repair_memodaydory_vane as vane
else:
    import rtm_repair_memodaydory_vane as vane

ASSUMED = F(19, 20)
SIZES = (16, 64, 256, 1024)
RATES = tuple(F(i, 40) for i in range(36, 41))
REGIMES = {"stable": False, "flipped": True}


@lru_cache(maxsize=32)
def _endpoints(n, assumed, flipped):
    """Integrate the fixed rule conditional on each cue being wrong or right."""
    gains = [[F(0), F(0)] for _ in range(2)]
    for delta in vane.buoy.DELTAS:
        reset = vane._policy(delta, F(1, 2), 0, False)
        for old in vane.buoy._history(delta, n):
            p = old[1] / sum(old)
            fresh = old[::-1] if flipped else old
            for cue in (False, True):
                belief = (1 - assumed) + (2 * assumed - 1) * (1 - p if cue else p)
                restricted = vane._policy(delta, belief, 0, True)
                result = gains[int(cue == flipped)]
                for mass, (a, c), (a0, c0) in zip(
                    fresh, restricted, reset, strict=True
                ):
                    result[0] += mass * (a - a0)
                    result[1] += mass * (c0 - c)
    return tuple(tuple(v / len(vane.buoy.DELTAS) for v in pair) for pair in gains)


def exact(n, assumed, r, flipped=False):
    """Evaluate the frozen assumption under an actual cue success rate r."""
    if type(n) is not int or n < 0 or type(flipped) is not bool:
        raise ValueError("Invalid history length or regime")
    assumed, r = map(vane.buoy._probability, (assumed, r))
    wrong, right = _endpoints(n, assumed, flipped)
    return {
        key: (1 - r) * bad + r * good
        for key, bad, good in zip(
            ("accuracyGain", "callsSaved"), wrong, right, strict=True
        )
    }


def boundary(n, assumed, flipped=False):
    """Solve (1-r) G_wrong + r G_right = 0 for a strict improvement above r."""
    wrong = exact(n, assumed, 0, flipped)["accuracyGain"]
    right = exact(n, assumed, 1, flipped)["accuracyGain"]
    if not wrong <= 0 < right:
        raise ValueError("No strict accuracy crossover in [0,1)")
    root = -wrong / (right - wrong)
    if exact(n, assumed, root, flipped)["accuracyGain"]:
        raise ArithmeticError("Nonzero gain at the break-even probability")
    return root


def _tails(m, p):
    """Yield k and integer Pr(X >= k) * denominator**m from m down to 0."""
    if type(m) is not int or m < 0:
        raise ValueError("Invalid calibration sample size")
    p = vane.buoy._probability(p)
    a, b = p.numerator, p.denominator
    denominator = b**m
    term = a**m
    total = 0
    for k in range(m, -1, -1):
        total += term
        yield k, total, denominator
        if k:
            # Descending binomial recurrence, retaining the common denominator.
            term = term * (k * (b - a)) // ((m - k + 1) * a) if a else int(k == 1)


def cutoff(m, null):
    """Smallest success count rejecting r <= null at 1/40, or m+1 if none.

    For a fixed threshold the upper tail is maximal at the null boundary.
    """
    for k, numerator, denominator in _tails(m, null):
        if 40 * numerator > denominator:
            return k + 1
    raise ArithmeticError("Binomial masses do not sum to one")


def power(m, threshold, r):
    """One-panel rejection probability at an actual Bernoulli rate r."""
    if (
        type(m) is not int
        or m < 0
        or type(threshold) is not int
        or not 0 <= threshold <= m + 1
    ):
        raise ValueError("Expected integers m >= 0 and 0 <= threshold <= m+1")
    r = vane.buoy._probability(r)
    if threshold == m + 1:
        return F(0)
    for k, numerator, denominator in _tails(m, r):
        if k == threshold:
            return F(numerator, denominator)
    raise ArithmeticError("Missing binomial tail")


def _numbers(changes):
    return {key: float(value) for key, value in changes.items()}


def report():
    """Return aggregate numbers, converting only the final probabilities."""
    n = vane.N
    roots = {key: boundary(n, ASSUMED, f) for key, f in REGIMES.items()}
    vulnerable = max(roots, key=roots.get)
    example = {}
    for key, flip in REGIMES.items():
        actual = 2 * ASSUMED - 1 if key == vulnerable else F(1)
        changes = exact(n, ASSUMED, actual, flip)
        if key == vulnerable and changes["accuracyGain"] >= 0:
            raise ArithmeticError("No adverse regime at the proposed average")
        example[key] = {"r": float(actual), **_numbers(changes)}
    rows = []
    for m in SIZES:
        required = {key: cutoff(m, p) for key, p in roots.items()}
        for r in RATES:
            powers = {key: power(m, k, r) for key, k in required.items()}
            joint = powers["stable"] * powers["flipped"]
            row = {"m": m, "r": float(r), "jointPower": float(joint)}
            for key, flip in REGIMES.items():
                changes = exact(n, ASSUMED, r, flip)
                # On failure of either independent test the fallback is reset.
                row[key] = {
                    "required": required[key],
                    "power": float(powers[key]),
                    **_numbers(changes),
                    "enabledAccuracyGain": float(joint * changes["accuracyGain"]),
                    "enabledCallsSaved": float(joint * changes["callsSaved"]),
                }
            rows.append(row)
    return {
        "boundaries": {
            key: {
                "value": float(p),
                "numerator": p.numerator,
                "denominator": p.denominator,
            }
            for key, p in roots.items()
        },
        "counterexample": example,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))

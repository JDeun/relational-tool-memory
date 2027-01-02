"""SPINETAIL. Learn a shared regime from independent two-event tools."""

import json
from collections import defaultdict
from fractions import Fraction as Q

# For a specified positive-majority trace of length three, likelihood
# p/128 and signed first moment z/2048, integrating out the uniform sign.
# Entries are high, low. Negative-majority traces have the opposite mean.
PATTERNS = ((1, (43, 19), (513, 49)), (3, (7, 15), (63, 15)))
SCALE = 10**32


def training(count):
    """Weights in units of 64**-count under keep.

    Agreement in modes 0,1 has weights 25,17 and disagreement 7,15.
    The pair's orientation is uninformative. Mode reversal negates both
    count differences. Thus the swap mass at (i,j) is keep at (-i,-j).
    """
    weights = {(0, 0): 1}
    for _ in range(count):
        nxt = defaultdict(int)
        for (i, j), w in weights.items():
            nxt[i + 1, j] += 25 * w
            nxt[i - 1, j] += 17 * w
            nxt[i, j + 1] += 7 * w
            nxt[i, j - 1] += 15 * w
        weights = dict(nxt)
    assert sum(weights.values()) == 64**count
    return weights


def estimate(a, b, p, z):
    """Training odds high:low, updated with the trial's own history."""
    return a * z[0] + b * z[1], 16 * (a * p[0] + b * p[1])


def scores(rows, normalizer):
    """Rows are (mode 0 high weight, mode 1 high weight, training mass).

    Only the squared errors have varying denominators. Enclose each
    nonnegative weighted rational individually to avoid constructing an
    enormous common denominator, then certify identical rounding at both
    endpoints. Sign and decision accuracy have fixed denominators.
    """
    low = width = sign = gain = total = 0
    for a, b, w in rows:
        total += w
        # Relabel modes by true quality for scoring only. In each pair
        # of sign-reflected traces the mode prior cancels their factor 2.
        for mult, p, z in PATTERNS:
            for j, (u, v) in enumerate(((a, b), (b, a))):
                num, den = estimate(u, v, p, z)
                assert num > 0
                x = w * mult
                err = num * 16 * p[j] - den * z[j]
                term, rem = divmod(
                    SCALE * x * err**2, normalizer * 128 * 256 * p[j] * den**2
                )
                low += term
                width += bool(rem)
                sign += x * z[j]
                # Always choose the alternative on a negative majority.
                if 3 * num > den:
                    gain += x * (3 * z[j] - 16 * p[j])
    assert total == normalizer
    return (
        Q(low, SCALE),
        Q(width, SCALE),
        Q(1, 2) + Q(sign, 4096 * normalizer),
        Q(2, 3) + Q(gain, 128 * 192 * normalizer),
    )


def display(risk):
    low, width, sign, choice = risk
    assert width < Q(1, 10**26)
    assert round(low, 15) == round(low + width, 15)
    return {"mse": float(round(low, 15)), "sign": float(sign), "choice": float(choice)}


def evaluate(n):
    mass = training(n)
    fixed = scores([(1, 0, 1)], 1)
    pooled = scores([(1, 1, 1)], 1)
    opposite = scores([(0, 1, 1)], 1)
    book = {}
    for swap, label in enumerate(("keep", "swap")):
        mix = []
        majority = 0
        for (i, j), x in mass.items():
            y = mass[-i, -j]
            # Prior odds for the two laws are 3:1. Use the training
            # posterior for MAP, without consulting the test history.
            a, b = 3 * x, y
            w = y if swap else x
            if (a >= b) != bool(swap):
                majority += w
            mix.append((b, a, w) if swap else (a, b, w))
        book[label] = {
            "fixed": opposite if swap else fixed,
            "pooled": pooled,
            "soft": scores(mix, 64**n),
            "map": scores([(1, 0, majority), (0, 1, 64**n - majority)], 64**n),
            "oracle": fixed,
        }
    book["prior"] = {
        k: tuple((3 * x + y) / 4 for x, y in zip(v, book["swap"][k], strict=True))
        for k, v in book["keep"].items()
    }
    return {
        label: {k: display(row) for k, row in tab.items()}
        for label, tab in book.items()
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {str(n): evaluate(n) for n in (0, 2, 8, 32, 128)},
            sort_keys=True,
            separators=(",", ":"),
        )
    )

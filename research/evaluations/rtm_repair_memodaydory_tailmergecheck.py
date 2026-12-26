"""Exact sign checks for a symmetric pair and one residual MLP."""


def _positive(u: int, v: int, n: int) -> bool:
    """Test u + v sqrt(n) > 0 for positive n, squaring only opposite signs."""
    if v == 0:
        return u > 0
    if v > 0:
        return u >= 0 or v * v * n > u * u
    return u > 0 and u * u > v * v * n


def verify(a: int, b: int, k: int) -> tuple[int, int, int, int]:
    """Return original, pre-merge and post-merge positive flags, then pre-merge clipping."""
    if (
        any(type(x) is not int for x in (a, b, k))
        or not 0 <= a <= 128
        or not -16 <= b <= 16
        or k not in (-1, 0, 1)
    ):
        raise ValueError(
            "Expected integer a in [0,128], b in [-16,16] and k in {-1,0,1}"
        )

    # In units of 1/d, the states are (d, +/-h, b). For any remaining
    # half-gap q, clearing the positive RMS denominator gives offset + slope*q².
    d, h = 4096, 4 * a
    n = d * d + h * h + b * b
    offset = b * (1_000_000 * (d * d + b * b) + 3 * d * d)
    slope = 1_000_000 * (b + 3 * d * k)
    original = int(offset + slope * h * h > 0)

    # The cap is sqrt(n)/20. Equality reaches the midpoint exactly.
    clipped = 400 * h * h > n
    if clipped:
        # Expand 400*q² = (20*h - sqrt(n))² without rounding the root.
        u = 400 * offset + slope * (400 * h * h + n)
        v = -40 * h * slope
        before = int(_positive(u, v, n))
    else:
        before = int(b > 0)

    # The MLP uses an even power of the second coordinate. The two third
    # coordinates therefore coincide and any later contraction preserves them.
    return original, before, original, int(clipped)

"""Independent integer checks for paired affine, RMS and quadratic readouts."""

import numpy as np


def _units(magnitude):
    """Positive binary32 in units of 2^-149, extending the top bin to 2^128."""
    exponent, fraction = divmod(magnitude, 1 << 23)
    if not exponent:
        return fraction
    return ((1 << 23) + fraction) << (exponent - 1)


def _matches(word, numerator, denominator, *, squared=False):
    """Test an exact signed value (or its signed square) against a binary32 cell."""
    sign, magnitude = divmod(int(word), 1 << 31)
    if not numerator:
        return word == 0  # The exact zeros here must be positive zeros.
    if sign != (numerator < 0) or not 0 < magnitude < 0x7F800000:
        return False

    # Midpoints have denominator 2^150. Work with absolute values so the
    # bounds can also be squared without changing the order for the RMS test.
    center = _units(magnitude)
    lower = center + _units(magnitude - 1)
    upper = center + _units(magnitude + 1)
    if squared:
        lower *= lower
        upper *= upper
    target = abs(numerator) << (300 if squared else 150)
    low, high = denominator * lower, denominator * upper
    if magnitude & 1:
        return low < target < high
    return low <= target <= high


def _endpoint(index):
    """Decode one mixed-radix endpoint in the prescribed enumeration."""
    i, tail = divmod(index, 4)
    b, c = divmod(tail, 2)
    return i - 3, 2 * b - 1, 2 * c


def _check_pair(index, pair, words):
    for source, ordinal in enumerate(divmod(index, 28)):
        i, b, c = _endpoint(ordinal)
        if tuple(pair[source]) != (i, b, c):
            raise ValueError(f"Unexpected endpoint at {index}, source {source}")
        # All three coordinates below are in units of 1/64.
        original_square = i**2 + (64 * b) ** 2 + (64 * c) ** 2
        for direction, orientation in enumerate((0, 1, -1)):
            step = orientation if source == 0 else -orientation
            x, y, z = i + step, 64 * b + step, 64 * c
            if (
                400 * ((x - i) ** 2 + (y - 64 * b) ** 2 + (z - 64 * c) ** 2)
                > original_square
            ):
                raise AssertionError("Write exceeds five percent of endpoint norm")

            # The RMS stabilizer contributes 3 * 64^2 * 2^-10 = 12.
            signed_square = 3 * x * abs(x)
            rms_denominator = x * x + y * y + z * z + 12
            quadratic = 64 * x + y * y - 4096
            affine, rms, quad = words[:, direction, source]
            if not (
                _matches(affine, x, 64)
                and _matches(rms, signed_square, rms_denominator, squared=True)
                and _matches(quad, quadratic, 4096)
            ):
                raise AssertionError(
                    f"Incorrect rounding at {index}, direction {direction}, source {source}"
                )


def _check_swap(words, swapped):
    if not np.array_equal(words, swapped[:, (0, 2, 1), ::-1]):
        raise AssertionError("Swapped pair changed the reversed readout")


def verify(grid, scores):
    """Check canonical order, write budget, one-round results and exchange symmetry."""
    if (
        not isinstance(grid, np.ndarray)
        or grid.shape != (784, 2, 3)
        or grid.dtype != np.int64
        or not isinstance(scores, np.ndarray)
        or scores.shape != (3, 784, 3, 2)
        or scores.dtype != np.float32
    ):
        raise ValueError(
            "Expected 784 int64 endpoint pairs and three binary32 readouts"
        )
    words = scores.view(np.uint32)
    for index, pair in enumerate(grid):
        _check_pair(index, pair, words[:, index])
        a, b = divmod(index, 28)
        _check_swap(words[:, index], words[:, 28 * b + a])
    return True

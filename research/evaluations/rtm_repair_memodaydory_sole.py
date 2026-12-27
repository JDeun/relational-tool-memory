"""SOLE. Exact one-bit storage in bounded finite 16-bit state alphabets."""

import json
from bisect import bisect_left
from fractions import Fraction as Q

SIGN = 1 << 15
MAG = SIGN - 1


class Format:
    """Unsigned magnitudes in exact units of the smallest positive subnormal."""

    def __init__(self, precision):
        if precision not in (7, 10):
            raise ValueError("expected fraction width 7 or 10")
        self.p = precision
        self.normal = 1 << precision
        bias = (1 << (14 - precision)) - 1
        self.inf = (2 * bias + 1) << precision
        self.one = bias << precision
        self.unit = 1 << (bias + precision - 1)
        self.maximum = self.inf // 2 - 1
        self.table = tuple(self.magnitude(i) for i in range(self.inf))

    def magnitude(self, m):
        e, f = divmod(m, self.normal)
        return f if not e else (self.normal + f) << (e - 1)

    def check(self, word):
        if not 0 <= word < 2 * SIGN or (word & MAG) >= self.inf:
            raise ValueError("word is not finite")

    def integer(self, word):
        self.check(word)
        x = self.table[word & MAG]
        return -x if word & SIGN else x

    def round_nearest(self, value):
        """Round exact integer units within the finite range, ties to even.

        An exact cancellation rounds to +0. The additive experiment never
        approaches overflow and neither term in a cancellation is zero.
        """
        x = abs(value)
        right = bisect_left(self.table, x)
        if right == len(self.table):
            raise OverflowError("outside the finite table")
        if self.table[right] != x:
            left = right - 1
            lo = x - self.table[left]
            hi = self.table[right] - x
            if lo < hi or (lo == hi and left % 2 == 0):
                right = left
        return right | (SIGN if value < 0 else 0)

    def offset(self, word, bit):
        if bit not in (0, 1) or word & MAG > self.one:
            raise ValueError("offset requires |x| <= 1 and one bit")
        shift = 2 * self.unit
        carrier = self.round_nearest(self.integer(word) + (-shift if bit else shift))
        # Restore using only the stored value, never the original bit or word.
        read = carrier >> 15
        restored = self.round_nearest(
            self.integer(carrier) + (shift if read else -shift)
        )
        return carrier, restored, read

    def pack(self, word, bit):
        self.check(word)
        if bit not in (0, 1):
            raise ValueError("invalid bit")
        m = word & MAG
        if m > self.maximum:
            raise OverflowError("declared symmetric interval exceeded")
        return bit * SIGN + 2 * m + (word >> 15)

    def unpack(self, carrier):
        self.check(carrier)
        r = carrier & MAG
        return ((r & 1) << 15) | (r >> 1), carrier >> 15


def capacity(fmt):
    # Invert every possible finite carrier, then try both signs just outside.
    inverses = 0
    for word in range(2 * SIGN):
        if word & MAG >= fmt.inf:
            continue
        x, bit = fmt.unpack(word)
        if fmt.pack(x, bit) != word:
            raise ArithmeticError("finite carrier failed to invert")
        inverses += 1
    failures = 0
    for s in (0, SIGN):
        for bit in (0, 1):
            try:
                fmt.pack(s + fmt.maximum + 1, bit)
            except OverflowError:
                failures += 1
    if inverses != 4 * (fmt.maximum + 1) or failures != 4:
        raise ArithmeticError("capacity boundary failed")
    return {
        "finite_carriers": inverses,
        "max_source_code": hex(fmt.maximum),
        "max_abs_source": str(Q(fmt.table[fmt.maximum], fmt.unit)),
        "first_excluded_code": hex(fmt.maximum + 1),
        "one_step_demand": 4 * (fmt.maximum + 2),
        "rejected_pairs": failures,
        "available_if_carrier_bounded_by_one": 2 * (fmt.one + 1),
        "minimum_carrier_limit_for_unit_sources": hex(2 * fmt.one + 1),
    }


def audit(fmt):
    groups = {}
    offsets = set()
    packed = set()
    maximum_error = 0
    for m in range(fmt.one + 1):
        for s in (0, SIGN):
            word = s + m
            kind = (
                ("minus_zero" if s else "plus_zero")
                if not m
                else ("subnormal" if m < fmt.normal else "normal")
            )
            counts = groups.setdefault(
                kind,
                {
                    "pairs": 0,
                    "offset_bit_errors": 0,
                    "offset_exact": 0,
                    "packed_bit_errors": 0,
                    "packed_exact": 0,
                },
            )
            for bit in (0, 1):
                y, x, b = fmt.offset(word, bit)
                offsets.add(y)
                maximum_error = max(
                    maximum_error, abs(fmt.integer(word) - fmt.integer(x))
                )
                code = fmt.pack(word, bit)
                packed.add(code)
                original, flag = fmt.unpack(code)
                counts["pairs"] += 1
                counts["offset_bit_errors"] += b != bit
                counts["offset_exact"] += x == word
                counts["packed_bit_errors"] += flag != bit
                counts["packed_exact"] += original == word
    total = {k: sum(row[k] for row in groups.values()) for k in groups["normal"]}
    n = 4 * (fmt.one + 1)
    # For each sign all representable |y| in [1,3] occur, and |y|-2 is
    # representable. Exact cancellation retains only the positive zero word.
    expected = 2 * (fmt.normal + fmt.normal // 2 + 1)
    if (len(packed), total["pairs"], total["packed_exact"]) != (n, n, n):
        raise ArithmeticError("inexact reversible encoding")
    if total["offset_bit_errors"] or total["packed_bit_errors"]:
        raise ArithmeticError("lost sign bit")
    if total["offset_exact"] != expected or len(offsets) != expected:
        raise ArithmeticError("unexpected offset image")
    return {
        "fraction_bits": fmt.p,
        "by_source": groups,
        "totals": total,
        "offset_distinct": len(offsets),
        "packed_distinct": len(packed),
        "offset_max_abs_error": str(Q(maximum_error, fmt.unit)),
        "capacity": capacity(fmt),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: audit(Format(p)) for k, p in (("fp16", 10), ("bf16", 7))},
            sort_keys=True,
        )
    )

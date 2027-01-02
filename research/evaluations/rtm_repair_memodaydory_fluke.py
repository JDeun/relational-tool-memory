"""FLUKE. Store one relationship bit in a bounded 16-bit word between reads."""

import json
from fractions import Fraction
from typing import NamedTuple

SIGN = 1 << 15
MASK = SIGN - 1


class Format(NamedTuple):
    exponent: int
    fraction: int

    @property
    def limit(self):
        """Number of finite magnitudes including zero, also the infinity code."""
        return ((1 << self.exponent) - 1) << self.fraction

    @property
    def unit(self):
        return ((1 << (self.exponent - 1)) - 1) << self.fraction

    @property
    def maximum(self):
        # 4*(bound+1) source pairs must fit in 2*limit finite words.
        return self.limit // 2 - 1

    def finite(self, word):
        return 0 <= word < 2 * SIGN and word & MASK < self.limit

    def magnitude(self, m):
        if not 0 <= m < self.limit:
            raise ValueError("invalid magnitude")
        e, f = divmod(m, 1 << self.fraction)
        bias = (1 << (self.exponent - 1)) - 1
        significand = f + (1 << self.fraction if e else 0)
        return significand * Fraction(2) ** (max(e, 1) - bias - self.fraction)


FORMATS = {"fp16": Format(5, 10), "bf16": Format(8, 7)}


def encode(fmt, word, bit, bound):
    """The symmetric source bound must be known to both ends of the codec."""
    if not 0 <= bound <= fmt.maximum or bit not in (0, 1) or not fmt.finite(word):
        raise ValueError("invalid format input or insufficient carrier capacity")
    m = word & MASK
    if m > bound:
        raise OverflowError("source requires separate storage")
    return bit * SIGN + (word >> 15) * (bound + 1) + m


def decode(fmt, stored, bound):
    if not 0 <= bound <= fmt.maximum or not fmt.finite(stored):
        raise ValueError("invalid stored word or bound")
    sign, m = divmod(stored & MASK, bound + 1)
    if sign > 1:
        raise ValueError("unused code")
    return (sign * SIGN + m, stored >> 15)


def interval(fmt, bound):
    used = set()
    checked = outside = zero = subnormal = 0
    for word in range(2 * SIGN):
        if not fmt.finite(word):
            continue
        m = word & MASK
        if m > bound:
            outside += 1
            continue
        checked += 1
        zero += int(m == 0)
        subnormal += int(0 < m < 1 << fmt.fraction)
        for bit in (0, 1):
            code = encode(fmt, word, bit, bound)
            if not fmt.finite(code) or decode(fmt, code, bound) != (word, bit):
                raise ArithmeticError("inexact round trip")
            used.add(code)
    # Independently partition the complete finite carrier space. Unused
    # carriers must never decode as legitimate source words.
    unused = 0
    for code in range(2 * SIGN):
        if not fmt.finite(code):
            continue
        if code in used:
            original, bit = decode(fmt, code, bound)
            if encode(fmt, original, bit, bound) != code:
                raise ArithmeticError("invalid inverse")
        else:
            try:
                decode(fmt, code, bound)
            except ValueError:
                unused += 1
            else:
                raise ArithmeticError("unused carrier accepted")
    if (
        checked != 2 * (bound + 1)
        or zero != 2
        or len(used) != 2 * checked
        or checked + outside != 2 * fmt.limit
        or unused + len(used) != 2 * fmt.limit
    ):
        raise ArithmeticError("cardinality mismatch")
    return {
        "bound": bound,
        "bound_hex": hex(bound),
        "max_abs": str(fmt.magnitude(bound)),
        "source_words": checked,
        "outside_words": outside,
        "zero_words": zero,
        "subnormal_words": subnormal,
        "pairs": 2 * checked,
        "distinct_carriers": len(used),
        "unused_carriers": unused,
        "max_carrier_magnitude": 2 * bound + 1,
        "zero_encodings": [
            [encode(fmt, s, b, bound) for b in (0, 1)] for s in (0, SIGN)
        ],
    }


def audit(fmt):
    capacity = 2 * fmt.limit
    maximum = interval(fmt, fmt.maximum)
    beyond = 4 * (fmt.maximum + 2)
    if maximum["pairs"] != capacity or beyond <= capacity:
        raise ArithmeticError("boundary is not maximal")
    return {
        "L": fmt.limit,
        "U": fmt.unit,
        "finite_words": capacity,
        "nonfinite_words": 2 * SIGN - capacity,
        "unit": interval(fmt, fmt.unit),
        "maximum": maximum,
        "one_step_demand": beyond,
        "one_step_shortfall": beyond - capacity,
        "unrestricted_demand": 2 * capacity,
        "unrestricted_shortfall": capacity,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: audit(v) for k, v in FORMATS.items()},
            sort_keys=True,
            separators=(",", ":"),
        )
    )

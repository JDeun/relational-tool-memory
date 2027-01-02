"""RYE. Reversible integer storage of 24 BF16 words plus three relation words.

Least significant bits of word 0 first. The 3-bit width and 48 relation
bits precede either the 24 raw words (mode zero) or an 8-bit exponent
base, 24 sign/fraction bytes, 24 offset codes and one literal exponent byte
per all-ones code in row order. Padding is zero. Decode before FP arithmetic.
"""

import json
from collections import Counter
from random import Random

SEED = 1780101
ROWS = 1024
HEADER = 3 + 48
CODES = HEADER + 8 + 24 * 8
RAW_BITS = HEADER + 384


def _check(words, n):
    if len(words) != n or any(type(x) is not int or not 0 <= x <= 65535 for x in words):
        raise ValueError(f"expected {n} unsigned 16-bit integers")


def _join(words):
    return sum(x << (16 * i) for i, x in enumerate(words))


def _split(x, n):
    return tuple((x >> (16 * i)) & 65535 for i in range(n))


def _best(exponents):
    """Minimize (bits, width, base). A densest interval can slide left until
    its upper edge touches an included exponent or its base reaches zero.
    """
    ordered = sorted(exponents)
    best = (1000, 0, 0)
    for width in range(1, 6):
        span = (1 << width) - 2
        left = 0
        for right, high in enumerate(ordered):
            base = max(0, high - span)
            while ordered[left] < base:
                left += 1
            k = 24 - (right - left + 1)
            best = min(best, (CODES + 24 * width + 8 * k, width, base))
    return best


def pack(state, relation):
    """Encode 24 and 3 uint16 words into a tuple of 24 or 28 uint16 words."""
    _check(state, 24)
    _check(relation, 3)
    header = _join(relation) << 3
    exponents = [(x >> 7) & 255 for x in state]
    bits, width, base = _best(exponents)
    if bits > 384:
        return _split(header | (_join(state) << HEADER), 28)

    data = width | header | (base << HEADER)
    escape = (1 << width) - 1
    tail = CODES + 24 * width
    for i, (exp, word) in enumerate(zip(exponents, state, strict=True)):
        data |= (((word >> 8) & 128) | (word & 127)) << (HEADER + 8 + 8 * i)
        code = exp - base
        if not 0 <= code < escape:
            code = escape
            data |= exp << tail
            tail += 8
        data |= code << (CODES + width * i)
    if tail != bits:
        raise ArithmeticError("size prediction mismatch")
    return _split(data, 24)


def mode(words):
    if not words:
        raise ValueError("empty record")
    width = words[0] & 7
    if width > 5 or len(words) != (24 if width else 28):
        raise ValueError("invalid width or record length")
    return width


def exceptions(words):
    """Count literal exponent bytes. A raw record has no escape codes."""
    width = mode(words)
    if not width:
        return 0
    escape = (1 << width) - 1
    codes = _join(words) >> CODES
    return sum(((codes >> (width * i)) & escape) == escape for i in range(24))


def used_bits(words):
    width = mode(words)
    return CODES + 24 * width + 8 * exceptions(words) if width else RAW_BITS


def unpack(words):
    """Recover exact input tuples, including NaN payloads and signed zeros."""
    _check(words, len(words))
    width = mode(words)
    data = _join(words)
    relation = _split(data >> 3, 3)
    if not width:
        if data >> RAW_BITS:
            raise ValueError("nonzero raw padding")
        return _split(data >> HEADER, 24), relation

    base = (data >> HEADER) & 255
    escape = (1 << width) - 1
    tail = CODES + 24 * width
    state = []
    for i in range(24):
        sign_frac = (data >> (HEADER + 8 + 8 * i)) & 255
        offset = (data >> (CODES + i * width)) & escape
        if offset == escape:
            exp = (data >> tail) & 255
            tail += 8
        else:
            exp = base + offset
            if exp > 255:
                raise ValueError("exponent overflow")
        state.append(((sign_frac & 128) << 8) | (exp << 7) | (sign_frac & 127))
    if tail > 384 or data >> tail:
        raise ValueError("invalid tail or padding")
    return tuple(state), relation


def _cluster(rng, outliers):
    """A nine-exponent band plus 0..7 distant, randomly located outliers."""
    center = rng.randint(48, 207)
    distant = set(rng.sample(range(24), outliers))
    state = []
    for i in range(24):
        if i in distant:
            exp = rng.randrange(185)
            if exp >= center - 35:
                exp += 71
        else:
            exp = center + rng.randint(-4, 4)
        state.append((rng.getrandbits(16) & 0x807F) | (exp << 7))
    return tuple(state)


def audit(rng, clustered):
    counts = Counter()
    escapes = Counter()
    bits = []
    words = []
    for i in range(ROWS):
        state = (
            _cluster(rng, i % 8)
            if clustered
            else tuple(rng.getrandbits(16) for _ in range(24))
        )
        relation = tuple(rng.getrandbits(16) for _ in range(3))
        packed = pack(state, relation)
        if unpack(packed) != (state, relation):
            raise ArithmeticError("round trip mismatch")
        counts[mode(packed)] += 1
        if mode(packed):
            escapes[exceptions(packed)] += 1
        bits.append(used_bits(packed))
        words.append(len(packed))
    return {
        "recovered": ROWS,
        "width_histogram": dict(counts),
        "compact_escape_histogram": dict(escapes),
        "exception_bits": 8 * sum(k * count for k, count in escapes.items()),
        "used_bits": sum(bits),
        "padding_bits": 16 * sum(words) - sum(bits),
        "max_used_bits": max(bits),
        "max_aligned_words": max(words),
        "aligned_words": sum(words),
        "raw_untagged_words": 27 * ROWS,
    }


if __name__ == "__main__":
    rng = Random(SEED)
    result = {
        "experiment": "RYE",
        "seed": SEED,
        "uniform": audit(rng, False),
        "clustered": audit(rng, True),
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))

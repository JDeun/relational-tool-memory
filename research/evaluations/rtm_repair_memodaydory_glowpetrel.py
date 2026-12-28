"""Code the possible signs of a linear response with a positive denominator."""

import json
from itertools import product


def sign(x):
    return int(x > 0) - int(x < 0)


def signs(b, c):
    return tuple(sign(b + y * c) for y in (-1, 0, 1))


FULL = tuple(sorted({signs(b, c) for b, c in product(range(-2, 3), repeat=2)}))
SHORT = tuple(t for t in FULL if 0 not in t)
LIMIT = len(SHORT) ** 12


def encode(rows):
    if len(rows) != 12:
        raise ValueError("twelve entries required")
    alphabet = SHORT if all(0 not in t for t in rows) else FULL
    value = 0
    for t in rows:
        value = value * len(alphabet) + alphabet.index(t)
    if alphabet is SHORT:
        return value.to_bytes(4, "big")
    return ((LIMIT << 16) + value).to_bytes(6, "big")


def decode(buf):
    if len(buf) < 4:
        raise ValueError("too short")
    head = int.from_bytes(buf[:4], "big")
    alphabet = SHORT if head < LIMIT else FULL
    count = 4 if alphabet is SHORT else 6
    if len(buf) < count:
        raise ValueError("incomplete")
    value = head if count == 4 else int.from_bytes(buf[:6], "big") - (LIMIT << 16)
    rows = []
    for _ in range(12):
        value, digit = divmod(value, len(alphabet))
        rows.append(alphabet[digit])
    if value:
        raise ValueError("invalid index")
    return tuple(reversed(rows)), count


def study():
    assert len(FULL) == 13 and len(SHORT) == 6
    assert LIMIT + (len(FULL) ** 12 + 65535) // 65536 <= 2**32
    for b, c in product(range(-16, 17), repeat=2):
        assert signs(b, c) in FULL
    count = 0
    for code in FULL:
        for j in range(12):
            rows = (SHORT[0],) * j + (code,) + (SHORT[-1],) * (11 - j)
            buf = encode(rows)
            assert decode(buf + buf) == (rows, len(buf))
            count += 1
    return {
        "patterns": FULL,
        "short": SHORT,
        "bits": [(len(k) ** 12 - 1).bit_length() for k in (SHORT, FULL)],
        "checks": count,
        "limit": LIMIT,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

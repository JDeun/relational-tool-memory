"""Retain enough evidence for one position-specific edit or deletion."""

import json
from itertools import product


def weights(n, k):
    return (int(k == 0) << n, int(k == n) << n)


def after(n, k, bit):
    return weights(n, k + 1 - 2 * bit), weights(n - 1, k - bit)


def signature(bits):
    n = len(bits)
    k = sum(bits)
    return weights(n, k), tuple(after(n, k, b) for b in bits)


def known(n):
    # Encoded state for a fixed length, with the old bit supplied on each valid edit.
    entries = {}
    for k in range(n + 1):
        code = (min(2, k), min(2, n - k))
        record = entries.setdefault(code, {})
        assert record.setdefault("base", weights(n, k)) == weights(n, k)
        for b in range(2):
            if (k if b else n - k) > 0:
                out = after(n, k, b)
                assert record.setdefault(b, out) == out
    for i, a in enumerate(entries.values()):
        for b in list(entries.values())[:i]:
            assert any(a[x] != b[x] for x in a.keys() & b.keys())
    return len(entries)


def run(n):
    row = {"n": n, "known": known(n), "many": n + 1, "verbatim": 2**n}
    if n <= 12:
        seq = list(product((0, 1), repeat=n))
        pos = len({signature(z) for z in seq})
        assert pos == (2**n if n <= 3 else 2 * n + 3)
        row["position"] = pos
        row["now"] = len({weights(n, sum(t)) for t in seq})
    return row


if __name__ == "__main__":
    print(json.dumps([run(n) for n in range(1, 33)], sort_keys=True))

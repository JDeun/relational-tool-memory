"""Operation counts with the initial state, not just the edits."""

import json


def count(n, k):
    assert n >= 2 and n & (n - 1) == 0
    depth = n.bit_length() - 1
    return {
        "n": n,
        "k": k,
        "full": 8 * n * (k + 1),
        "prefix": 8 * n + 4 * k * (n + 1),
        "tree": 16 * (n - 1) + 8 + (16 * depth + 8) * k,
        "first": 16 * (n - 2) + 16 * (k + 1),
    }


def compare(n):
    rows = [count(n, 2**i) for i in range(8)]
    limits = {}
    for name in ("full", "prefix"):
        diff = count(n, 0)["tree"] - count(n, 0)[name]
        delta = (
            count(n, 1)[name]
            - count(n, 0)[name]
            - (count(n, 1)["tree"] - count(n, 0)["tree"])
        )
        if delta > 0:
            k = diff // delta + 1
            assert (
                count(n, k)["tree"] < count(n, k)[name]
                and count(n, k - 1)["tree"] >= count(n, k - 1)[name]
            )
            limits[name] = k
        else:
            limits[name] = None
    return {
        "n": n,
        "first_win": limits,
        "extra": {"tree": 8 * (n - 1), "prefix": 4 * (n - 1), "first": 8, "full": 0},
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps([compare(n) for n in (8, 32, 128, 512)], sort_keys=True))

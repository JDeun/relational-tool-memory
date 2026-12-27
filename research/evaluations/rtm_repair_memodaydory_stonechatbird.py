"""Audit the sign table separately from the retained observation log."""

import json

import rtm_repair_memodaydory_cloudlark as c


def flip(s, i, b):
    a = list(s[i])
    assert a[b]
    a[b] -= 1
    a[1 - b] += 1
    return s[:i] + (tuple(a),) + s[i + 1 :]


def study(n=6):
    states = [s for level in c.levels(n) for s in sorted(level)]
    table = {}
    for s in states:
        for i in c.m.K:
            k = c.key(s, i)
            table.setdefault(k, c.label(k)[0])

    def lookup(state):
        return tuple(table[c.key(state, k)] for k in c.m.K)

    edits = 0
    for s in states:
        assert lookup(s) == c.label(s)
        for i in c.m.K:
            for b in (0, 1):
                if not s[i][b]:
                    continue
                t = flip(s, i, b)
                u = flip(t, i, 1 - b)
                v = flip(u, i, b)
                assert (s, t) == (u, v)
                assert (
                    lookup(t) == c.label(t)
                    and lookup(u) == c.label(s)
                    and lookup(v) == c.label(t)
                )
                edits += 1
    labels = 4 * len(states)
    return {
        "edits": edits,
        "keys": len(table),
        "sorted_bytes": (len(table) + 7) // 8,
        "bits": labels,
        "bytes": (labels + 7) // 8,
        "raw_events": 32**n,
        "raw_bits": (32**n - 1).bit_length(),
        "counts_bits": (len(c.levels(n)[-1]) - 1).bit_length(),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

"""Read an exact decision on demand and replay the original follow-up after an edit."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_oaktit as t


def optimize(w, y):
    @cache
    def rec(ids):
        if all(y[i] == y[ids[0]] for i in ids):
            return 0, -1
        vals = []
        for bit in range(6):
            left = tuple(i for i in ids if not i & (1 << bit))
            if left and len(left) < len(ids):
                right = tuple(i | (1 << bit) for i in left)
                vals.append((rec(left)[0] + rec(right)[0], bit))
        v, b = min(vals)
        return v + sum(w[i] for i in ids), b

    root = tuple(range(64))
    optimum = rec(root)[0]
    total = 0
    for i in root:
        ids = root
        while (bit := rec(ids)[1]) >= 0:
            ids = tuple(j for j in ids if not (i ^ j) & (1 << bit))
            total += w[i]
        assert y[i] == y[ids[0]]
    assert total == optimum
    states = rec.cache_info().currsize
    rec.cache_clear()
    return str(Q(total, sum(w))), states


def replay(law, rows):
    # Any actually observed follow-up stays in the ledger after correcting an earlier reading.
    checks = changed = 0
    for j, old in enumerate(rows):
        chosen = old["ask"]
        for obs in t.SIGNS if chosen in t.TESTS else (None,):

            def result(i, a=chosen, r=obs):
                w = t.mass(law, i)
                if r is not None:
                    w = t.measure(w, law, t.TESTS.index(a), r)
                return w, t.now(w, 0)[1]

            start = result(j)
            log = (j, chosen, obs, start[1])
            for bit in range(6):
                old_bit = (j >> bit) & 1
                k = t.put(j, bit, 1 - old_bit)
                new = result(k)
                updated = []
                for p, (cause, h) in zip(start[0], t.HIDDEN, strict=True):
                    d = (
                        (2 * old_bit - 1)
                        * h
                        * t.mean(cause, bit // 2)
                        * law[1 + bit // 2]
                    )
                    assert (p * (16 - d)) % (16 + d) == 0
                    updated.append(p * (16 - d) // (16 + d))
                assert tuple(updated) == new[0]
                assert start == result(t.put(k, bit, old_bit))
                assert new == result(t.put(j, bit, 1 - old_bit))
                assert log == (j, old["ask"], obs, start[1])
                checks += 1
                changed += new[1] != start[1]
    return checks, changed


def study():
    out = []
    for law in t.LAWS:
        w = [sum(t.mass(law, i)) for i in range(64)]
        rows = [t.classify(law, i) for i in range(64)]
        metrics = {k: optimize(w, [r[k] for r in rows]) for k in rows[0]}
        out.append({"read": metrics, "replay": replay(law, rows)})
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

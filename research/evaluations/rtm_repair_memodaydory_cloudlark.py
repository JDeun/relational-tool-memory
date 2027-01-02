"""Minimize the exact signed posterior transducer for bounded horizons."""

import json
from functools import cache
from math import comb

import rtm_repair_memodaydory_woodowl as m


def children(s):
    return [m.p.update(s, i, b) for i in m.K for b in (1, -1)]


def levels(n):
    rows = [{m.p.START}]
    for i in range(n):
        rows.append({t for s in rows[-1] for t in children(s)})
        assert len(rows[-1]) == comb(8 + i, 7)
    return rows


def key(s, i):
    return (s[i], *sorted(s[:i] + s[i + 1 :]))


@cache
def label(s):
    return m.actions(s, m.MIX)


def study(n=6):
    child = {}
    rows = []
    witness = None
    for d, states in reversed(list(enumerate(levels(n)))):
        classes = {}
        current = {}
        same = {}
        for s in sorted(states):
            tails = tuple(child[t] for t in children(s)) if d < n else ()
            sig = label(s), tails
            current[s] = classes.setdefault(sig, len(classes))
            old = same.setdefault(label(s), s)
            if not witness and d < n and old != s:
                for k, (a, b) in enumerate(
                    zip(children(old), children(s), strict=True)
                ):
                    if label(a) != label(b):
                        witness = {
                            "depth": d,
                            "u": old,
                            "v": s,
                            "start": label(s),
                            "tool": k // 2,
                            "sign": 1 - 2 * (k % 2),
                            "after": (label(a), label(b)),
                        }
                        break
        rows.append(
            {
                "n": d,
                "states": len(states),
                "sorted": len({tuple(sorted(s)) for s in states}),
                "target": len({key(s, i) for s in states for i in m.K}),
                "now": len(same),
                "classes": len(classes),
            }
        )
        child = current
    return {"rows": rows[::-1], "witness": witness}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

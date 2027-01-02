"""Only correct the reported outcome. Never rewrite the historical policy."""

import json
from itertools import product
from math import log2

import rtm_repair_memodaydory_bronzepetrel as b

U = [0, 2, 0, 1, 0, 2, 1, 2, 0, 2]


def h(p):
    return -float(p) * log2(p) - float(1 - p) * log2(1 - p)


def policy(d, u):
    mass = [sum(v for (_, j), v in d.items() if u == b.P[j][a]) for a in range(3)]

    def info(m):
        high = b.Q(11, 16)
        low = b.Q(7, 32)
        return round(
            h(m * high + (1 - m) * low) - float(m) * h(high) - float(1 - m) * h(low), 12
        )

    return max(range(3), key=lambda a: info(mass[a])), tuple(
        int(m > b.Q(1, 2)) for m in mass
    )


def ledger(bits, locked=None, first=0, snapshot=None):
    d = b.start() if snapshot is None else snapshot
    acts = []
    past = []
    for t in range(first, len(bits)):
        past.append(d)
        if t and t % 2 == 0:
            d = b.change(d)
        a = locked[t] if locked is not None else policy(d, U[t])[0]
        d = b.observe(d, U[t], a, bits[t])
        acts.append(a)
    return d, acts, past


def study():
    counts = [0] * 6
    for pattern in product(range(2), repeat=3):
        y = list(pattern) * 3 + [1]
        d, acts, past = ledger(y)
        a, ans = policy(d, 1)
        for t, snap in enumerate(past):
            z = y.copy()
            z[t] ^= 1
            updated = ledger(z, acts, t, snap)[0]
            whole = ledger(z, acts)[0]
            fresh = ledger(z)[1]
            assert whole == updated
            assert (
                ledger(y, acts, t, snap)[0] == d
                and ledger(z, acts, t, snap)[0] == whole
            )
            nexta, nextans = policy(updated, 1)
            for k, test in enumerate(
                (
                    True,
                    updated != d,
                    nexta != a,
                    nextans != ans,
                    fresh != acts,
                    ledger(z, fresh)[0] != updated,
                )
            ):
                counts[k] += int(test)
    return dict(
        zip(
            ["checks", "distribution", "next", "prediction", "rewrite", "wrong_state"],
            counts,
            strict=True,
        )
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

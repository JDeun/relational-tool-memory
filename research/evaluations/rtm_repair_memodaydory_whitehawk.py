"""Resolve a recording error before or after selecting the next diagnostic."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_tawnyowl as o
from rtm_repair_memodaydory_tawnyowl import p


def policy(bits, when):
    true = shown = p.START
    actions = []
    for k, bit in enumerate(bits):
        act = p.value(shown, len(bits) - k)[1]
        actions.append(act)
        true = p.update(true, act, bit)
        shown = p.update(shown, act, bit ^ int(k == 0 and when != 0))
        if when == k + 1:
            shown = true
    j = p.choice(shown)
    return true, true if when == len(bits) + 1 else shown, j, actions


def experiment(n, when):
    totals = Counter()
    for bits in product((0, 1), repeat=n):
        true, shown, j, actions = policy(bits, when)
        z = p.evidence(true)
        totals["mass"] += z
        idx = o.selected(shown)
        if idx:
            totals["declare"] += z
            totals["confirmed"] += true[(idx - 1) // 2][(idx - 1) % 2]
        totals["action"] += z * int(j != p.choice(true))
        totals["different"] += z * int(actions != policy(bits, 0)[3])
        initial = 0
        d = [a - b for a, b in true[2 * j : 2 * j + 2]]
        for u, r in product((0, 1), repeat=2):
            guess = p.predict(shown, j, u, r)
            assert guess[0] ^ guess[1] == r
            initial += z + (-1) ** (guess[0] ^ u) * (d[0] + (-1) ** r * d[1])
        assert initial <= 4 * (z + p.gain(true))
        if when <= n:
            assert initial == 4 * (z + p.gain(true))
        totals["hits"] += initial
    denominator = 16 * (1 << n)
    assert totals["mass"] == denominator
    answer = str(Q(totals["hits"], 8 * denominator))
    return dict(
        when=when,
        pair=answer,
        single=answer,
        **{
            k: str(Q(totals[k], denominator))
            for k in ("action", "different", "declare", "confirmed")
        },
    )


def study(n):
    rows = [experiment(n, i) for i in range(n + 3)]
    assert rows[0]["pair"] == rows[1]["pair"] == p.record(n)["plan"]
    assert Q(rows[n]["pair"]) >= Q(rows[n + 1]["pair"]) >= Q(rows[n + 2]["pair"])
    return rows


if __name__ == "__main__":
    print(json.dumps(study(8), sort_keys=True))

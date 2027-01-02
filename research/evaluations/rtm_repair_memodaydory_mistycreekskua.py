"""Withdraw and reinstate a possibly wrong certificate on a fixed chosen history."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r

SEEDS = range(330901001, 330901009)
NAMES = ("cert", "old_hidden", "cert_old_hidden", "cert_calc", "cert_adjust")


def restore(ar, coef, models, seq, trust):
    p = r.initial(ar, coef, trust)
    s = r.readers(ar, p, models, False)["memory"]
    return [r.snapshot(s, s.see(*e[:3]), s.h) for e in seq]


def withdraw(ar, flips, coef, models, seq, audit):
    # The same public archive is used in both versions. Damage is for scoring only.
    t = audit["t"]
    issued = restore(ar, coef, models, seq, True)
    revoked = restore(ar, coef, models, seq, False)
    assert revoked == [e[4] for e in seq]
    assert issued == restore(ar, coef, models, seq, True)
    if t < 0:
        for e in seq:
            for k in NAMES:
                e[3][k] = e[3]["memory"]
        return
    cert = r.readers(ar, r.initial(ar, coef, True), models, False)
    free = r.readers(ar, r.initial(ar, coef, False), models, False)["memory"]
    keep = {key: cert[key] for key in ("memory", "newcalc", "adjust")}
    for e in seq[:t]:
        for s in (*keep.values(), free):
            s.see(*e[:3])
        for key in NAMES:
            e[3][key] = e[3]["memory"]
    on = keep["memory"]
    crossed = deepcopy(free)
    other = deepcopy(on)
    crossed.h = on.h.copy()
    other.h = free.h.copy()
    assert (
        crossed.history == free.history == on.history == other.history
        and np.array_equal(free.p, crossed.p)
        and np.array_equal(on.p, other.p)
    )
    audit["versions"] = [
        float(abs(free.p - on.p).sum() / 2),
        float(abs(free.h - on.h).max()),
    ]
    audit["edited"] = []
    for j, e in enumerate(seq[t:], t):
        y = on.see(*e[:3])
        assert r.snapshot(on, y, on.h) == issued[j]
        assert r.snapshot(free, free.see(*e[:3]), free.h) == revoked[j]
        e[3].update(
            cert=y,
            old_hidden=crossed.see(*e[:3]),
            cert_old_hidden=other.see(*e[:3]),
            cert_calc=keep["newcalc"].see(*e[:3]),
            cert_adjust=keep["adjust"].see(*e[:3]),
        )
        audit["edited"].append(
            [
                int(r.q.rank(e[3][left]) != r.q.rank(e[3][right]))
                for left, right in (
                    ("memory", "cert"),
                    ("memory", "old_hidden"),
                    ("cert", "cert_old_hidden"),
                )
            ]
        )


def run(*args, **kw):
    return r.run(*args, hook=withdraw, **kw)


def study(seeds):
    return r.model.study(
        seeds,
        train=r.r.train,
        run=run,
        paths_fn=lambda: r.PATHS,
        cls=r.r.State,
        execute=r.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""Adaptive or fixed validation counts and correction after a clarification."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_meadowhawk as m


def front(s, n, count, rates, paid):
    if count == 0:
        return m.plan(s, n, rates, paid, False)[2]
    a, b = [front(m.add(s, m.CHECK, v), n - 1, count - 1, rates, paid) for v in (0, 1)]
    return m.join(a, b, m.CHECK, sum(m.like(s, rates)) * 8**n)


@cache
def run(s, n, rates, truth, paid):
    k = m.plan(s, n, rates, paid, True)[1]
    state = m.like(s, truth)
    z = sum(state)
    if k < 0:
        out = m.decide(s, rates)[0]
        err = sum(
            w * sum(a is not None and a != b for a, b in zip(out, r[:4], strict=True))
            for w, r in zip(state, m.ROWS, strict=True)
        )
        return tuple(x * 8**n for x in (16 * err, 4 * out.count(None) * z, 0, 0))
    a, b = [run(m.add(s, k, v), n - 1, rates, truth, paid) for v in (0, 1)]
    return m.join(a, b, k, z * 8**n)


def audit(rates, paid, n=6):
    def walk(old, fixed, log, left, diff):
        k = m.plan(old, left, rates, paid, True)[1]
        diff = diff or k != m.plan(fixed, left, rates, paid, True)[1]
        if k < 0:
            rebuilt = m.ZERO
            for i, b in log:
                rebuilt = m.add(rebuilt, i, b)
            assert rebuilt == fixed
            trace = []
            cur = old
            for step in range(4):
                trace.append((m.like(cur, rates), m.decide(cur, rates)[0]))
                if log:
                    i, b = log[0]
                    bit = b ^ (step % 2)
                    cur = m.add(m.add(cur, i, 1 - bit, -1), i, bit)
                    assert cur == (old if step % 2 else fixed)
            assert trace[:2] == trace[2:]
            q = sum(trace[1][0]) * 8**left
            delta = sum(a != b for a, b in zip(trace[0][1], trace[1][1], strict=True))
            return q, diff * q, (delta > 0) * q, delta * q
        children = [
            walk(
                m.add(old, k, b ^ int(not log)),
                m.add(fixed, k, b),
                log + ((k, b),),
                left - 1,
                diff,
            )
            for b in (0, 1)
        ]
        return tuple(map(sum, zip(*children, strict=True)))

    z, d, c, s = walk(m.ZERO, m.ZERO, (), n, False)
    assert z == sum(m.j.PR[0]) * len(rates) * 8**n
    return {"actions": Q(d, z), "answers": Q(c, z), "positions": Q(s, 4 * z)}


def trial(rates, paid, n=6):
    exact = m.plan(m.ZERO, n, rates, paid, True)
    fixed = [front(m.ZERO, n, k, rates, paid) for k in range(n + 1)]
    best = min((m.cost(v, paid), i, v) for i, v in enumerate(fixed))
    assert exact[0] <= best[0] and run(m.ZERO, n, rates, rates, paid) == exact[2]
    actual = {
        p: m.summary(run(m.ZERO, n, rates, (p,), paid), (p,), n, paid) for p in m.MIX
    }
    return {
        "rates": rates,
        "paid": paid,
        "first": exact[1],
        "best": best[1],
        "front": m.summary(best[2], rates, n, paid),
        "adaptive": m.summary(exact[2], rates, n, paid),
        "actual": actual,
        "audit": audit(rates, paid, n),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(r, p) for r in (m.FIRM, m.MIX) for p in (0, 1)],
            sort_keys=True,
            default=str,
        )
    )

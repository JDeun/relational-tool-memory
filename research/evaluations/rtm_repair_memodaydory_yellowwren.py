"""Reversible updates of the belief, preserving the earlier actions and their costs."""

import json
from itertools import product

import rtm_repair_memodaydory_redtailedjay as m

A = (m.Z, m.V, m.V)


def replay(p, history):
    for a, z in zip(A, history):
        p = m.update(p, a, z)
    return p


def change(p, a, z):
    return m.normalize(
        tuple(w * m.prob(h, a, -z) / m.prob(h, a, z) for w, h in zip(p, m.H))
    )


def review(r):
    p = m.prior(r)
    cross = sum(
        d * z * sum(w * m.prob(h, m.V, d) * m.prob(h, m.Z, z) for w, h in zip(p, m.H))
        for d, z in product((-1, 1), repeat=2)
    )
    # Copying the same fair noise at H=0 leaves each observation marginally fair.
    shared = cross + r
    assert 1 - cross / (m.V * m.Z) == r
    tests = changed = state = 0
    for history in product((-1, 1), repeat=3):
        old = replay(p, history)
        utterance = m.terminal(old)
        paid = 10 + 17 + 17
        log = [(history, utterance, paid)]
        for i, a in enumerate(A):
            corrections = []
            now = old
            for step in (1, -1, 1):
                corrections.append((i, step))
                now = change(now, a, history[i] * step)
                obs = tuple(
                    -z if j == i and sum(s for _, s in corrections) else z
                    for j, z in enumerate(history)
                )
                exact = replay(p, obs)
                assert now == exact and m.terminal(now) == m.terminal(exact)
                if step == -1:
                    assert now == old and m.terminal(now) == utterance
            tests += 1
            changed += m.terminal(now) != utterance
            state += now != old
            assert log == [(history, utterance, 44)]
    return {
        "r": str(r),
        "tests": tests,
        "changed": changed,
        "state": state,
        "cross": str(cross),
        "wrong": str(1 - shared / (m.V * m.Z)),
    }


if __name__ == "__main__":
    print(json.dumps([review(r) for r in m.GRID], sort_keys=True))

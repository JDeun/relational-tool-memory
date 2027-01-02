"""Finite observation model. No hidden setting is an argument to the policy."""

from itertools import product

from rtm_parser_cases497 import count

TESTS = ("", '"u,v",m', r"u\,v,m", r'"u,v",m\,n,d\,e')
COST = (0, 6, 6, 12)
STATES = range(4)


def matrix(tool):
    return tuple(tuple(count(tool, s, x) if x else 0 for s in STATES) for x in TESTS)


def mass(reference, state):
    return 9 ** (2 - (reference ^ state).bit_count())


def prior(old, report):
    return tuple(mass(old, s) * mass(report, s) for s in STATES)


def read(weight, signs):
    a = sum(w for w, sign in zip(weight, signs, strict=True) if sign)
    b = sum(weight) - a
    assert a + b > 0
    return int(a >= b), max(a, b)


def filter_history(weight, table, journal):
    events = {}
    for uid, action, obs in journal:
        if uid in events and events[uid] != (action, obs):
            raise ValueError("conflicting source")
        events[uid] = (action, obs)
    return tuple(
        w if all(table[a][s] == o for a, o in events.values()) else 0
        for s, w in enumerate(weight)
    )


def decide(weight, table, signs):
    utility = []
    for a, col in enumerate(table):
        good = sum(
            read(filter_history(weight, table, [("trial", a, o)]), signs)[1]
            for o in set(col)
        )
        utility.append(good * 100 - COST[a] * sum(weight))
    return max(range(4), key=utility.__getitem__)


def ledger(tool):
    # Old snapshot and a newly transcribed two-sensor report. Keep the values.
    return [(count(tool, s, '"i,j",k'), count(tool, s, r"p\,r,v")) for s in STATES]


def run_policy(tool, margins):
    table = matrix(tool)
    code = ledger(tool)
    assert len(set(code)) == 4 and len(set(table[3])) == 4
    signs = [v >= 0 for v in margins]
    traces = []
    for old, received in product(code, repeat=2):
        weight = prior(code.index(old), code.index(received))
        before = read(weight, signs)[0]
        action = decide(weight, table, signs)
        for current in STATES:
            obs = count(tool, current, TESTS[action]) if action else 0
            journal = [("fresh", action, obs)] if action else []
            corrected = filter_history(weight, table, journal)
            answer = read(corrected, signs)[0]
            assert filter_history(weight, table, journal * 2) == corrected
            restored = filter_history(weight, table, [])
            assert restored == weight and read(restored, signs)[0] == before
            reapplied = filter_history(restored, table, journal)
            assert reapplied == corrected and read(reapplied, signs)[0] == answer
            traces.append([action, obs, before, answer, list(corrected)])
    return traces

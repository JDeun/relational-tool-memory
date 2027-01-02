"""Choose the two validation targets after seeing the respective reports."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_mountainwren as f

ACT = ("VN", "NV", "CN", "NC")
DEN = 32 * 16 * 32768**4


def key(log, t):
    return log[: t - 1] + (tuple((v, "N", 0) for v, _, _ in log[t - 1]),)


def action(log, t):
    return "".join(k for _, k, _ in log[t - 1])


def choose(table, j):
    return max(ACT, key=lambda a: table[a][j])


@cache
def paths():
    out = {}
    for pair in product(ACT, repeat=2):
        for log in f.logs(pair):
            dist = tuple(f.masses(log, k) for k in f.RATES)
            row = f.plus(dist)
            out[log] = dist, f.score(row, f.decisions(row))
    return out


def resolve(j):
    table = defaultdict(lambda: defaultdict(list))
    fixed = defaultdict(list)
    for log, (_, score) in paths().items():
        table[key(log, 4)][action(log, 4)].append(score)
        fixed[(action(log, 2), action(log, 4))].append(score)
    second = {}
    mid = defaultdict(list)
    early = defaultdict(lambda: defaultdict(list))
    for state, options in table.items():
        values = {a: f.plus(opts) for a, opts in options.items()}
        assert len({v[3] for v in values.values()}) == 1
        b = second[state] = choose(values, j)
        first = action(state, 2)
        mid[first].append(values[b])
        early[key(state, 2)][first].append(values[b])
    front = {}
    whole = []
    for state, options in early.items():
        values = {a: f.plus(opts) for a, opts in options.items()}
        assert len({v[3] for v in values.values()}) == 1
        a = front[state] = choose(values, j)
        whole.append(values[a])
    preset = max(fixed, key=lambda p: f.plus(fixed[p])[j])
    partial = choose({a: f.plus(o) for a, o in mid.items()}, j)
    base = f.plus(fixed[preset])
    half = f.plus(mid[partial])
    allv = f.plus(whole)
    assert allv[3] == base[3] == half[3] == DEN and base[j] <= half[j] <= allv[j]
    return (
        front,
        second,
        {
            "fixed": f.fractions(base),
            "half": f.fractions(half),
            "best": f.fractions(allv),
            "preset": preset,
            "first": partial,
        },
    )


def run(j):
    front, second, result = resolve(j)
    rows = defaultdict(list)
    schedule = defaultdict(int)
    count = 0
    for log, (dist, v) in paths().items():
        a = front[key(log, 2)]
        b = second[key(log, 4)]
        if a != action(log, 2) or b != action(log, 4):
            continue
        count += 1
        schedule[a + "-" + b] += v[-1]
        predict = f.decisions(f.plus(dist))
        for k, row in zip(f.RATES, dist, strict=True):
            rows[k].append(f.score(row, predict))
    assert sum(schedule.values()) == DEN and count == 1024
    return dict(
        **result,
        n=count,
        actions={k: Q(v, DEN) for k, v in schedule.items()},
        rates={k: f.fractions(f.plus(t)) for k, t in rows.items()},
    )


if __name__ == "__main__":
    print(json.dumps([run(j) for j in range(3)], default=str, sort_keys=True))

"""Distinguishable score states for a single reversible source edit."""

import json
from itertools import product


def kept(labels, k, moves):
    own = [[] for _ in range(k)]
    tail = [[] for _ in range(k)]
    for i, s in enumerate(labels):
        for j in range(k):
            if j == s:
                own[j] = (own[j] + [i])[-2:]
                tail[j] = []
            elif moves:
                tail[j].append(i)
    return {(i, j) for j in range(k) for i in own[j] + tail[j]}


def formula(labels, k, moves):
    n = len(labels)
    return sum(
        min(2, labels.count(j))
        + (
            n - max((i + 1 for i, u in enumerate(labels) if u == j), default=0)
            if moves
            else 0
        )
        for j in range(k)
    )


def check(labels, k):
    n = len(labels)
    actions = (
        [(-1, -1)]
        + [(i, -1) for i in range(n)]
        + [(i, j) for i, v in enumerate(labels) for j in range(k) if j != v]
    )
    direct = []
    for idx, new in actions:
        latest = [None] * k
        for i, old in enumerate(labels):
            s = new if idx == i else old
            if s >= 0:
                latest[s] = (i, s)
        direct.extend(latest)
    short = direct[: (1 + n) * k]
    selected = []
    for moves, answers in ((False, short), (True, direct)):
        coords = kept(labels, k, moves)
        assert len(coords) == formula(labels, k, moves)
        assert coords == set(answers) - {None}
        selected.append(coords)
    outputs = [set(), set()]
    for values in product((0, 1), repeat=n * k):
        expected = tuple(
            values[i * k + j] if t else -1 for t in direct for i, j in [t or (0, 0)]
        )
        for h, seq in enumerate((short, direct)):
            memory = {(i, j): values[i * k + j] for i, j in selected[h]}
            decoded = tuple(memory[t] if t else -1 for t in seq)
            assert decoded == expected[: len(seq)]
            outputs[h].add(decoded)
    assert [len(a) for a in outputs] == [2 ** len(g) for g in selected]
    return [len(t) for t in selected]


def study():
    rows = []
    for k, limit in ((2, 5), (3, 3)):
        for n in range(1, limit + 1):
            table = [check(seq, k) for seq in product(range(k), repeat=n)]
            rows.append(
                {
                    "k": k,
                    "n": n,
                    "patterns": len(table),
                    "assignments": len(table) * 2 ** (k * n),
                    "min": list(map(min, zip(*table, strict=True))),
                    "max": list(map(max, zip(*table, strict=True))),
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

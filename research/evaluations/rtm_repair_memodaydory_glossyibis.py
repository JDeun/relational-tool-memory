"""A repair changes subsequent choices but cannot replace a foregone check."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_plainmartin as p
from rtm_repair_memodaydory_plainmartin import f


def flip(log):
    (r, a, o), b = log[0]
    return (((-r, a, o), b),) + log[1:]


def trial(j):
    first, last, opt = p.resolve(j)
    paths = p.paths()
    result = []
    for correction in range(4):
        rows = []
        different = 0
        swaps = 0
        for log, (dist, v) in paths.items():
            error = flip(log)
            a = first[p.key(log if correction == 0 else error, 2)]
            if a != p.action(log, 2):
                continue
            b = last[p.key(log if correction <= 1 else error, 4)]
            if b != p.action(log, 4):
                continue
            different += v[-1] * int(
                a != first[p.key(log, 2)] or b != last[p.key(log, 4)]
            )
            before = f.decisions(f.plus(paths[error][0]))
            after = f.decisions(f.plus(dist))
            swaps += v[-1] * int(before[int(j == 2)] != after[int(j == 2)])
            answer = before if correction == 3 else after
            rows.append(f.score(f.plus(dist), answer))
            restored = flip(error)
            assert paths[restored][0] == dist and flip(restored) == error
            assert (before, after) == tuple(
                f.decisions(f.plus(paths[t][0]))
                for t in (flip(restored), flip(flip(restored)))
            )
        score = f.plus(rows)
        assert score[-1] == p.DEN and len(rows) == 1024
        result.append(
            {
                "correct": correction,
                "hits": f.fractions(score),
                "actions": Q(different, p.DEN),
                "edits": Q(swaps, p.DEN),
            }
        )
    assert opt["best"] == result[0]["hits"]
    assert all(result[i]["hits"][j] >= result[i + 1]["hits"][j] for i in range(3))
    return result


if __name__ == "__main__":
    print(json.dumps([trial(i) for i in (0, 2)], default=str, sort_keys=True))

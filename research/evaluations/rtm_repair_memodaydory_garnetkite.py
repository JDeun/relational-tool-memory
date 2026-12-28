"""Terminal linear rank, including the normalization constraint."""

import json

import rtm_repair_memodaydory_rowanowl as a

A = ((1, 1, 1), (1, -1, -1), (-1, 1, -1))


def dimension(n, lag):
    bank = a.states(n)
    rows = [
        [lag * s[i] * task[a.M.index(k)] for k, s in bank]
        for task in A
        for i in range(n)
    ]
    full = [[1] * len(bank)]
    post = [[int(k == j) for k, _ in bank] for j in a.M]
    out = [a.rank(full + rows) - 1, a.rank(full + rows + post) - 1]
    assert out == [3 * n * int(lag != 0), 3 * n * int(lag != 0) + 2]
    return out


def counter(sign):
    bank = [(x, sign * x) for x in a.S]
    before = [sum(row[i] for row in bank) // 2 for i in range(2)]
    # The first sign flips iff the second sign is negative.
    after = sum(x * y for x, y in bank) // 2
    return [before, after]


def study():
    return {
        "dims": [[dimension(n, a.Q(3, 5)), dimension(n, a.Q(0))] for n in range(1, 5)],
        "example": [counter(s) for s in a.S],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

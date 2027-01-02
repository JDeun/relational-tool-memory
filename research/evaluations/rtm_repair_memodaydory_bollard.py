"""BOLLARD: exhaustive binary controls on public abstract inputs only."""

import json
from itertools import product

BITS = (0, 1)


def read(pair, b, weak, signal):
    """Return initial answer, answer after the policy, and whether to check."""
    ask = bool(weak and pair[0] != pair[1])
    return pair[b], pair[b ^ (signal if ask else 0)], ask


def paths(pair, b, weak, signal):
    f0, f1 = pair
    return tuple(
        read(table, b, weak, signal) for table in (pair, (f0, 1 - f0), (1 - f1, f1))
    )


def hits(rows):
    """One count per path, separately before and after requesting checks."""
    return [
        [sum(p[i][stage] == y for p, y in rows) for i in range(3)] for stage in range(2)
    ]


def paired():
    count = complementary = identical = fewer = 0
    for table in product(BITS, repeat=8):
        complementary += all(
            a != b for a, b in zip(table[::2], table[1::2], strict=True)
        )
        for role, x, weak, noise, signal in product(BITS, repeat=5):
            start = (2 * role + x) * 2
            pair = table[start : start + 2]
            rows = [(paths(pair, b, weak, signal), x ^ b ^ noise) for b in BITS]
            for internal, left, right in hits(rows):
                if 2 * internal != left + right:
                    raise ArithmeticError((table, rows))
            if pair[0] != pair[1]:
                if any(not (p[0] == p[1] == p[2]) for p, _ in rows):
                    raise ArithmeticError("complementary choices diverge")
                identical += 1
            for p, _ in rows:
                calls = tuple(r[2] for r in p)
                if calls != (bool(weak and pair[0] != pair[1]), bool(weak), bool(weak)):
                    raise ArithmeticError("bad call count")
                fewer += int(calls[0] < calls[1])
            count += 1
    return {
        "functions": 256,
        "complementaryFunctions": complementary,
        "matchedPairs": count,
        "pairsWithOppositeAnswers": identical,
        "rowsWithFewerRequests": fewer,
        "beforeAndAfterEqualities": 2 * count,
    }


def unpaired():
    # Balanced signs, targets and commands, but each (role,command) lacks its twin.
    rows = []
    for role, x in product(BITS, repeat=2):
        b = role ^ x
        rows.append((paths((role, role), b, 0, 0), x ^ b))
    return hits(rows)


def simultaneous():
    same = failed = 0
    for a, b, c, d in product(BITS, repeat=4):
        if a != d or b != c:  # A=0,B=1 or A=1,B=0
            continue
        same += 1
        if a == c or b == d:
            if not a == b == c == d:
                raise ArithmeticError("nonconstant failure")
            failed += 1
    return {
        "frames": 16,
        "agreeOnDifferentCommands": same,
        "alsoFailReversalOnEqualCommands": failed,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "paired": paired(),
                "unpairedHitsInternalFixed0Fixed1": unpaired(),
                "twoModes": simultaneous(),
            },
            indent=2,
            sort_keys=True,
        )
    )

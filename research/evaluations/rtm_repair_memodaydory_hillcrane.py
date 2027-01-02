"""A counterexample can rule out a complete rule without ruling out its terms."""

import json
from collections import defaultdict

from rtm_repair_memodaydory_verdigrisjay import atoms, encode, forms


def index(code):
    db = defaultdict(list)
    for a, v in code.items():
        db[v].append(a)
    return db


def propose(code, db, y):
    for a, v in code.items():
        for b in db.get(y ^ v, ()):
            if a < b or a == b == 0:
                yield a, b


def check(n, m):
    keys = atoms(n)
    scan = keys[:m]
    code = encode(keys, scan)
    db = index(code)
    brute = defaultdict(set)
    for a, b in forms(keys):
        brute[code[a] ^ code[b]].add((a, b))
    impossible = 0
    for y in range(1 << m):
        got = list(propose(code, db, y))
        assert len(got) == len(set(got)) and set(got) == brute.get(y, set())
        impossible += int(not got)
    full = encode(keys, [(1 << n) - 1])
    pair = (3, 5)
    assert full[3] == full[5] == 1 and pair in set(propose(full, index(full), 0))
    return {
        "n": n,
        "m": m,
        "forms": sum(map(len, brute.values())),
        "queries": 1 << m,
        "rejected": impossible,
        "lookups": len(keys) + 1,
        "max_set": max(map(len, brute.values())),
    }


def study():
    return [check(n, m) for n in range(4, 8) for m in (3, 6, 9)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

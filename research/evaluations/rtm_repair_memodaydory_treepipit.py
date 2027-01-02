"""TREEPIPIT. Finite codebooks supporting arbitrary edits on the prior grid."""

import json
from itertools import product

import rtm_repair_memodaydory_weka as w


def codes(r, j):
    patterns = []
    for x, y, v in product(w.AXES, w.AXES, w.b.SIG):
        cases = [
            w.plan(w.b.read(w.b.prior(i, x, y), r, j, v), r, j) for i in range(1, 8)
        ]
        decisions = tuple(q[0] for q in cases)
        scores = tuple((q[0], q[1]) for q in cases)
        patterns.append((decisions, scores))
    rows = {}
    for m, name in enumerate(("action", "posterior")):
        seq = [z[m] for z in patterns]
        table = sorted(set(seq))
        index = {key: i for i, key in enumerate(table)}
        for key in seq:
            for i, k in product(range(7), repeat=2):
                word = index[key]
                assert tuple(table[word][v] for v in (i, k, i, k)) == tuple(
                    key[v] for v in (i, k, i, k)
                )
        rows[name] = {
            "one": max(len({z[i] for z in seq}) for i in range(7)),
            "all": len(table),
            "bits": (len(table) - 1).bit_length(),
        }
    return {"r": r, "second": j, **rows}


def study():
    return {
        "rows": [codes(r, j) for r, j in product(w.GAINS, w.ACTIONS)],
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

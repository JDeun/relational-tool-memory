"""SNOWFINCH. Identifiability of a source and its encoding with failed requests."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

SIGNS = (1, -1)
RATES = tuple(Q(i, 4) for i in range(5))
FAILURES = ("retain", "opposite")
VIEWS = ("b", "b_h", "b_success", "b_report")
BINS = tuple(product(SIGNS, repeat=2))


def noise(observed, true):
    return Q(3 if observed == true else 1, 4)


def signature(c, e, q, failure, view):
    """Return the two observable laws, marginalizing the hidden request outcome.

    Ordinary bins are (B,H). Request bins are B, or (B,second sign) in
    lexicographic order with + first. A failed request can retain a natural
    + source. Success denotes execution itself, not equality to that source.
    """
    assert failure in FAILURES and view in VIEWS
    ordinary = defaultdict(Q)
    request = defaultdict(Q)
    for o, h, b in product(SIGNS, repeat=3):
        weight = Q(1, 2) * noise(h, o)
        ordinary[b, h] += weight * noise(b, e * c * o)
        for ok, p in ((1, q), (-1, 1 - q)):
            source = c * o if ok < 0 and failure == "retain" else ok
            joint = weight * p * noise(b, e * source)
            if view == "b":
                request[b] += joint
            elif view == "b_h":
                request[b, h] += joint
            elif view == "b_success":
                request[b, ok] += joint
            else:
                for report in SIGNS:
                    request[b, report] += joint * noise(report, ok)
    result = (
        tuple(ordinary[k] for k in BINS),
        tuple(request[k] for k in (SIGNS if view == "b" else BINS)),
    )
    assert all(sum(law) == 1 for law in result)
    return result


def summarize(failure, view, rates=RATES):
    """Assume the limiting observable frequencies of both actions are known."""
    groups = defaultdict(list)
    for c, e, q in product(SIGNS, SIGNS, rates):
        key = signature(c, e, q, failure, view)
        groups[key].append((c, e, q))

    rows = []
    ambiguous = ceiling = Q(0)
    for (ordinary, request), members in groups.items():
        # q is a nuisance parameter. Sum over it before guessing the law pair.
        law_mass = defaultdict(Q)
        for c, e, _ in members:
            law_mass[c, e] += noise(c, 1) * noise(e, 1) / len(rates)
        mass = sum(law_mass.values())
        if len(law_mass) > 1:
            ambiguous += mass
        best = max(law_mass.values())
        ceiling += best
        rows.append(
            {
                "ordinary": ordinary,
                "request": request,
                "members": members,
                "mass": mass,
                "best_mass": best,
                "laws": len(law_mass),
            }
        )
    assert sum(row["mass"] for row in rows) == 1
    assert 0 <= 1 - ceiling <= ambiguous <= 1
    return {
        "classes": len(rows),
        "ambiguous_mass": ambiguous,
        "pair_ceiling": ceiling,
        "partition": rows,
    }


if __name__ == "__main__":
    result = {f: {v: summarize(f, v) for v in VIEWS} for f in FAILURES}
    print(json.dumps(result, sort_keys=True, default=str, separators=(",", ":")))

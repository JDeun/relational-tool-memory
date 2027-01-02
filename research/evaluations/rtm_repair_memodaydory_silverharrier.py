"""Overlap, clipping bias, and attainable values of an unlogged action."""

import json
from fractions import Fraction as Q

MASS = (Q(1, 4), Q(1, 2), Q(1, 4))
RATE = ((Q(4, 5), Q(2, 5)), (Q(3, 10), Q(7, 10)), (Q(3, 5), Q(11, 20)))
POLICY = (1, 0, 0)


def evaluate(e):
    dist = []
    matched = correct = missing = known = Q(0)
    for w, rates, t, p in zip(MASS, RATE, POLICY, (e, 1 - e, e), strict=True):
        prop = p if t else 1 - p
        if prop:
            known += w * rates[t]
        else:
            missing += w
        for a, pa in enumerate((1 - p, p)):
            if not pa:
                continue
            for y in (0, 1):
                weight = w * pa * (rates[a] if y else 1 - rates[a])
                yes = int(a == t)
                matched += weight * yes
                correct += weight * yes * y

                def score(b, cut=Q(0), prob=pa, reward=y, agrees=yes):
                    return b + agrees * (reward - b) / max(prob, cut)

                dist.append(
                    (
                        weight,
                        [
                            score(Q(0)),
                            score(Q(1, 2)),
                            score(rates[t]),
                            score(Q(0), Q(1, 5)),
                        ],
                    )
                )
    assert sum(w for w, _ in dist) == 1
    cols = []
    if e:
        for j in range(4):
            mean = sum(w * z[j] for w, z in dist)
            var = sum(w * (z[j] - mean) ** 2 for w, z in dist)
            cols.append([str(mean), str(var)])
        assert all(v[0] == str(known) for v in cols[:3])
    return {
        "rate": str(e),
        "match": str(correct / matched),
        "interval": list(map(str, (known, known + missing))),
        "methods": cols,
    }


def study():
    return [evaluate(e) for e in (Q(1, 2), Q(1, 5), Q(1, 20), Q(0))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

"""HAWKOWL. Exact risk from two measurements per latent historical error."""

import json
from fractions import Fraction as Q
from math import comb

TRUTH = (7, 4, 1)


def probs(p, r, mode):
    # F is correct with probability p/8. A probe is accurate with r/4.
    a = p * r + (8 - p) * (4 - r)
    if mode == "single":
        return (4 * (32 - a), 0, 4 * a)
    if mode == "same":
        return (4 * (32 - a), 0, 4 * a)
    return (
        p * (4 - r) ** 2 + (8 - p) * r * r,
        16 * r * (4 - r),
        p * r * r + (8 - p) * (4 - r) ** 2,
    )


def counts(n, r, mode):
    rows = [probs(p, r, mode) for p in TRUTH]
    assert all(sum(x) == 128 for x in rows)
    oracle = wrong = 0
    for m in range(n + 1 if rows[0][1] else 1):
        mixed = comb(n, m) * rows[0][1] ** m
        for h in range(n - m + 1):
            weights = [hi**h * lo ** (n - m - h) for lo, _, hi in rows]
            factor = mixed * comb(n - m, h)
            oracle += factor * max(weights)
            if mode != "single":
                naive = [probs(p, r, "single") for p in TRUTH]
                guesses = [
                    hi ** (2 * h + m) * lo ** (2 * n - 2 * h - m) for lo, _, hi in naive
                ]
                decision = max(range(3), key=guesses.__getitem__)
                wrong += factor * weights[decision]
    total = 3 * 128**n
    assert oracle >= wrong
    return Q(oracle, total), Q(wrong, total)


def study():
    out = {}
    for r in (3, 4):
        values = []
        first = {}
        for n in range(1, 65):
            single = counts(n, r, "single")[0]
            same, naive_same = counts(n, r, "same")
            pair, naive_pair = counts(n, r, "pair")
            twice = counts(2 * n, r, "single")[0]
            assert same == single
            vals = {
                "single": single,
                "same": same,
                "pair": pair,
                "distinct": twice,
                "naive_same": naive_same,
                "naive_pair": naive_pair,
            }
            for k, v in vals.items():
                if v > Q(19, 20):
                    first.setdefault(k, n)
            values.append({"n": n, **{k: str(v) for k, v in vals.items()}})

        def stat(key, values=values):
            return sum(Q(v["distinct"]) > Q(v[key]) for v in values)

        out[str(r)] = {
            "first": first,
            "rows": values,
            "better": {k: stat(k) for k in ("same", "pair")},
            "largest_optimism": {
                k: str(max(Q(v["distinct"]) - Q(v[k]) for v in values))
                for k in ("naive_same", "naive_pair")
            },
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
